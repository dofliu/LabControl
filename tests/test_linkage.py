"""滑塊曲柄。

預期值由兩個銷的距離不變、死點的幾何、能量守恆，或以連桿的力列式的 SciPy 積分取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from test_mechanical import INERTIA, SOLVERS, Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.blocks.linkage import SliderCrank
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.linearization import linearize, operating_point

LIBRARY = load_library()
KIND = SliderCrank.spec.type_id
# 曲柄半徑、連桿長度、偏置：一般、很短的連桿、正負偏置。
SIZES = [(0.03, 0.1, 0.0), (0.05, 0.0501, 0.0), (0.03, 0.1, 0.02), (0.04, 0.07, -0.025)]
sizes = pytest.mark.parametrize("size", SIZES)


def given(size, **params):
    return dict(zip(("crank", "rod", "offset"), size, strict=True)) | params


def values(block, w, angle, load=0.0):
    return block.outputs(0.0, (w, angle, load), np.zeros(0), np.zeros(0))


def drive(size, *, inertia=0.002, torque=None, body=None, force=None, **params):
    """曲柄的慣量加上滑塊曲柄。"""
    net = Net()
    outside = {"outside": True} if params.get("friction") else {}
    motor = net.add(INERTIA, "曲柄", {"inertia": inertia, "signs": "+-", **outside, **(body or {})})
    link = net.add(KIND, "機構", given(size, **params), w1=(motor, "w"), angle1=(motor, "angle"))
    net.join(motor, t2=(link, "t1"), t1=0.0 if torque is None else torque)
    if params.get("load"):
        net.join(motor, added=(link, "added"))
    if outside:
        net.join(motor, friction=(link, "friction"))
    if force is not None:
        net.join(link, f2=force)
    return net, motor, link


def motion(size, times, inertia, mass, state, torque=0.0, force=0.0, rub=0.0):
    """獨立積分：曲柄與滑塊各自列式，以連桿的力 ``p`` 保持兩個銷的距離，不使用折算慣量。

    回傳曲柄的角度、角速度，以及滑塊的位置與速度；滑塊的運動另外積分。
    """
    r, rod, offset = size

    def slope(t, y):
        angle, w, x, v = y
        sin, cos = math.sin(angle), math.cos(angle)
        dx, dy = x - r * cos, offset - r * sin  # 由曲柄銷到滑塊
        ux, uy = v + r * sin * w, -r * cos * w
        turn = r * (dx * sin - dy * cos)  # 距離平方的一半對角度的微分
        # 未知數：角加速度、滑塊加速度、連桿的力除以長度。
        left = [[inertia, 0, -turn], [0, mass, -dx], [turn, dx, 0]]
        late = ux**2 + uy**2 + (dx * r * cos + dy * r * sin) * w**2
        push = -force - rub * np.sign(v)
        alpha, a, _ = np.linalg.solve(left, [torque, push, -late])
        return [w, alpha, v, a]

    angle, w = state
    s = math.sqrt(rod**2 - (r * math.sin(angle) - offset) ** 2)
    x = r * math.cos(angle) + s
    v = -r * w * (math.sin(angle) + (r * math.sin(angle) - offset) * math.cos(angle) / s)
    found = solve_ivp(slope, (0, times[-1]), [angle, w, x, v], "DOP853", times,
                      rtol=1e-11, atol=1e-13, max_step=0.001 if rub else np.inf)  # fmt: skip
    assert found.success
    return found.y


# --- 幾何 ---


@sizes
def test_pins_keep_their_distance(size):
    """位置使兩個銷的距離等於連桿的長度，速度使距離的變化率是 0；角度可以超過一圈。"""
    r, rod, offset = size
    block = SliderCrank("機構", given(size))
    for angle in np.linspace(-9, 9, 181):
        v, x, _ = values(block, 7.0, angle)
        dx, dy = x - r * math.cos(angle), offset - r * math.sin(angle)
        assert dx > 0 and math.hypot(dx, dy) == pytest.approx(rod, rel=1e-12)
        ux, uy = v + 7 * r * math.sin(angle), -7 * r * math.cos(angle)
        assert dx * ux + dy * uy == pytest.approx(0, abs=1e-14)


@sizes
def test_dead_centres_and_stroke(size):
    """死點：曲柄和連桿成一直線。速度與傳回的力矩是 0，兩側的方向相反，位置和畢氏定理相同。"""
    r, rod, offset = size
    far, near = math.asin(offset / (rod + r)), math.pi + math.asin(offset / (rod - r))
    ends = [math.sqrt((rod + way * r) ** 2 - offset**2) for way in (1, -1)]
    block = SliderCrank("機構", given(size, load=2.0, friction=3.0))
    for angle, place, way in ((far, ends[0], -1), (near, ends[1], 1)):
        for turn in (0, 2 * math.pi, -4 * math.pi):
            v, x, back, added, rub = values(block, 5.0, angle + turn, 40.0)
            assert x == pytest.approx(place, rel=1e-12)
            assert (v, back, rub) == pytest.approx((0, 0, 0), abs=1e-11)
            assert added == pytest.approx(0, abs=1e-20)
        after, before = (values(block, 5.0, angle + d)[0] for d in (1e-3, -1e-3))
        assert after * way > 0 > before * way
    # 由最近的死點起算時，位置在 0 與行程之間，速度不變。
    moved = SliderCrank("機構", given(size, zero="near"))
    places = [values(moved, 1.0, a)[1] for a in np.linspace(0, 7, 2001)]
    assert values(moved, 1.0, near)[1] == pytest.approx(0, abs=1e-15)
    assert min(places) >= -1e-15 and max(places) == pytest.approx(ends[0] - ends[1], rel=1e-4)
    assert values(moved, 3.0, 1.0)[0] == values(block, 3.0, 1.0)[0]


@sizes
def test_power_is_the_same_on_both_sides(size):
    rng = np.random.default_rng(3)
    block = SliderCrank("機構", given(size, friction=2.5))
    for w, angle, load in rng.uniform(-9, 9, (50, 3)):
        v, _, back, rub = values(block, w, angle, load)
        assert back * w == pytest.approx(load * v, abs=1e-14)
        assert rub * abs(w) == pytest.approx(2.5 * abs(v), abs=1e-14)
        assert rub >= 0


def test_inertia_force_agrees_with_the_textbook_series():
    """連桿很長時，滑塊的加速度接近 −r ω² (cos θ + (r/l) cos 2θ)，差距隨 (r/l)³ 縮小。"""
    r, w, mass = 0.03, 20.0, 1.5
    gaps = []
    for ratio in (0.1, 0.05):
        block = SliderCrank("機構", {"crank": r, "rod": r / ratio, "load": mass})
        worst = 0.0
        for angle in np.linspace(0.2, 2.8, 14):
            v, _, back, _ = values(block, w, angle)
            series = -r * w**2 * (math.cos(angle) + ratio * math.cos(2 * angle))
            worst = max(worst, abs(back * w / (mass * v) - series) / (r * w**2))
        gaps.append(worst)
    assert gaps[0] < 1e-3 and gaps[1] == pytest.approx(gaps[0] / 8, rel=0.05)


# --- 運動 ---


@sizes
@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_motion_follows_the_force_in_the_rod(size, solver):
    """滑塊很重、曲柄很輕，轉過好幾個死點：和分開列式的 SciPy 積分相同。"""
    start = (0.4, 25.0)
    body = {"initial_angle": start[0], "initial_speed": start[1]}
    net, motor, link = drive(size, load=1.2, torque=0.3, force=4.0, body=body)
    refs = [(motor, "angle"), (motor, "w"), (link, "x2"), (link, "v2")]
    # 連桿只比曲柄長一點時，在死點附近轉折很急，定步長須縮小。
    step = "0.00005" if solver == "rk4" and size in (SIZES[1], SIZES[3]) else "0.0005"
    t, *found = net.run(*refs, stop=1, step=step, solver=solver, **tight(solver))
    exact = motion(size, t, 0.002, 1.2, start, torque=0.3, force=4.0)
    assert exact[0][-1] - exact[0][0] > 4 * math.pi and np.ptp(exact[1]) > 3
    near = 1e-4 if solver == "rk4" else 1e-5
    for one, other in zip(found, exact, strict=True):
        assert one == pytest.approx(other, abs=near * np.abs(other).max())


@pytest.mark.parametrize("solver", SOLVERS)
def test_energy_is_kept_without_losses(solver):
    """自由轉動，滑塊接彈簧：曲柄與滑塊的動能和彈簧的能量，合計不變。"""
    net, motor, link = drive(SIZES[2], load=0.8, zero="near", body={"initial_speed": 30})
    spring = net.add("mechanical.spring", "彈簧", {"stiffness": 300}, a=(link, "x2"))
    net.join(link, f2=(spring, "f"))
    refs = [(motor, "w"), (link, "v2"), (link, "x2")]
    step = "0.00002" if solver == "euler" else "0.0005"
    _, w, v, x = net.run(*refs, stop=0.5, step=step, solver=solver, **tight(solver))
    energy = 0.002 * w**2 / 2 + 0.8 * v**2 / 2 + 300 * x**2 / 2
    assert np.ptp(w) > 5 and np.abs(v).max() > 0.5
    assert energy == pytest.approx(energy[0], rel=2e-2 if solver == "euler" else 1e-6)


@sizes
def test_slider_drives_the_crank(size):
    """由滑塊的力推動曲柄：在死點推不動，離開死點後，動能等於力做的功。"""
    dead = math.asin(size[2] / (size[1] + size[0]))
    for start in (dead, dead + 0.3):
        net, motor, link = drive(size, force=50.0, body={"initial_angle": start})
        refs = [(motor, "w"), (link, "x2")]
        _, w, x = net.run(*refs, stop=0.1, solver="rk45", **tight("rk45"))
        if start == dead:
            assert np.abs(w).max() < 1e-6
        else:
            assert w[1] > 0 and np.abs(w).max() > 5
            assert 0.002 * w**2 / 2 == pytest.approx(50 * (x[0] - x), abs=1e-7)


# --- 摩擦 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_friction_follows_scipy_across_dead_centres(solver):
    size, start = SIZES[2], (0.4, 40.0)
    body = {"initial_angle": start[0], "initial_speed": start[1]}
    net, motor, link = drive(size, load=0.8, friction=5.0, body=body)
    refs = [(motor, "angle"), (motor, "w"), (link, "x2"), (link, "v2")]
    t, *found = net.run(*refs, stop=0.4, step="0.0005", solver=solver, **tight(solver))
    exact = motion(size, t, 0.002, 0.8, start, rub=5.0)
    assert exact[0][-1] > 2 * math.pi and exact[1].min() > 1
    for one, other in zip(found, exact, strict=True):
        assert one == pytest.approx(other, abs=1e-4 * np.abs(other).max())


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_friction_takes_energy_from_the_path_until_it_stops(solver):
    """失去的動能是摩擦力乘以滑塊走過的路程；最後速度剛好是 0。"""
    r = 0.03
    net, motor, link = drive((r, 0.1, 0.0), load=0.8, friction=5.0, body={"initial_speed": 40})
    refs = [(motor, "angle"), (motor, "w"), (link, "v2"), (link, "x2")]
    t, angle, w, v, x = net.run(*refs, stop=3, step="0.0005", solver=solver, **tight(solver))
    assert w[-1] == 0 and v[-1] == 0 and np.ptp(angle[t > 2.9]) == 0
    turns, rest = divmod(angle[-1], 2 * math.pi)
    # 由最遠的死點開始，每半圈走一個行程。
    along = (r + 0.1) - x[-1]
    path = 4 * r * turns + (along if rest < math.pi else 4 * r - along)
    assert turns >= 1
    assert 5 * path == pytest.approx(0.002 * 40**2 / 2, rel=1e-3)


@pytest.mark.parametrize("angle", [0.5, 1.5, 4.0])
def test_torque_needed_to_start(angle):
    """靜止時，力矩大於摩擦力乘以每 1 rad 的移動量才會轉動。"""
    r, rod, step = 0.03, 0.1, 1e-6
    place = lambda a: r * math.cos(a) + math.sqrt(rod**2 - (r * math.sin(a)) ** 2)  # noqa: E731
    needed = 5.0 * abs(place(angle + step) - place(angle - step)) / (2 * step)
    for scale, way in ((0.999, 0), (1.001, 1), (-0.999, 0), (-1.001, -1)):
        net, motor, _ = drive((r, rod, 0.0), load=0.8, friction=5.0, torque=scale * needed,
                              body={"initial_angle": angle})  # fmt: skip
        w = net.run((motor, "w"), stop=0.05, solver="rk45")[1]
        assert np.sign(w[-1]) == way


# --- 接線與檢查 ---


@pytest.mark.parametrize("load", [0.0, 1.5])
def test_declared_dependencies_are_complete(load):
    """逐一改變輸入，受影響的輸出和宣告的相同；沒有質量時，力矩不受速度影響。"""
    block = SliderCrank("機構", given(SIZES[2], load=load, friction=2.0))
    base = np.array([3.0, 1.1, 7.0])
    names, ports = [p.name for p in block.input_ports], [p.name for p in block.output_ports]
    told = block.define_dependencies()
    assert ports == ["v2", "x2", "t1", *(["added"] if load else []), "friction"]
    for i, name in enumerate(names):
        other = base.copy()
        other[i] += 0.5
        before, after = values(block, *base), values(block, *other)
        changed = {p for p, a, b in zip(ports, before, after, strict=True) if a != b}
        assert changed == {p for p in ports if name in told[p]}


def test_complete_loop_is_not_an_algebraic_loop():
    """速度、位置、力矩、折算慣量與摩擦都接上，滑塊另接彈簧與阻尼，仍然可以編譯。"""
    net, _, link = drive(SIZES[0], load=1, friction=1)
    spring = net.add("mechanical.spring", "彈簧", None, a=(link, "x2"))
    damper = net.add("mechanical.damper", "阻尼", None, a=(link, "v2"))
    both = net.add("math.sum", "合計", None, u1=(spring, "f"), u2=(damper, "f"))
    net.join(link, f2=(both, "y"))
    compile_model(net.model)
    assert all(p.severity is Severity.HINT for p in net.model.check().problems)


def test_unused_outputs_are_reported():
    net = Net()
    net.add(KIND, "機構", {"load": 1, "friction": 1}, w1=1, angle1=0)
    found = {p.error.port for p in net.model.check().problems if p.severity is Severity.WARNING}
    assert found >= {"added", "friction"}


def test_tuning_while_running():
    """執行中可以改變質量與尺寸；轉不過去的尺寸會拒絕，保持原本的值。"""
    net, motor, link = drive(SIZES[0], load=0.5, body={"initial_speed": 10})

    def change(simulation):
        for refused, words in (({"rod": 0.02}, "轉不過去"), ({"load": 0}, "改變埠")):
            with pytest.raises(LabControlError, match=words):
                simulation.tune(link, refused)
        simulation.tune(link, {"offset": 0.01})

    t, angle, x = net.run((motor, "angle"), (link, "x2"), stop=0.5, then=change)
    for offset, use in ((0.0, t < 0.5), (0.01, t > 0.5)):
        dx, dy = x[use] - 0.03 * np.cos(angle[use]), offset - 0.03 * np.sin(angle[use])
        assert np.hypot(dx, dy) == pytest.approx(np.full(use.sum(), 0.1), rel=1e-12)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"crank": 0}, "曲柄半徑"),
        ({"rod": -1}, "連桿長度"),
        ({"crank": 0.1, "rod": 0.1}, "轉不過去"),
        ({"crank": 0.25, "rod": 0.5, "offset": -0.25}, "轉不過去"),
        ({"load": -1}, "滑塊的質量"),
        ({"friction": Quantity(1, "N*m")}, "滑塊的摩擦力"),
        ({"zero": "far"}, "位置的零點"),
    ],
)
def test_wrong_parameters(params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        SliderCrank("機構", params)
    assert caught.value.fix


def test_linearization_with_a_spring():
    """曲柄停在 90° 附近，由彈簧拉住：線性化的剛性和位能的二階微分相同。"""
    r, rod, stiffness, start, mass = 0.03, 0.1, 400.0, 1.4, 0.7

    def place(a):
        return r * math.cos(a) + math.sqrt(rod**2 - (r * math.sin(a)) ** 2)

    net, motor, link = drive((r, rod, 0.0), load=mass, body={"initial_angle": start})
    push = net.add("sources.constant", "推動", {"value": 0.0})
    spring = net.add("mechanical.spring", "彈簧", {"stiffness": stiffness, "rest": 0.08},
                     a=(link, "x2"))  # fmt: skip
    net.join(link, f2=(spring, "f"))
    net.model.disconnect((motor, "t1"))  # 換成有名稱的來源，才能選為輸入
    net.join(motor, t1=(push, "y"))
    system = linearize(net.model, "推動", [(motor, "angle")], operating_point(net.model, 0)).system
    h = 1e-4
    energy = [stiffness * (place(start + d) - 0.08) ** 2 / 2 for d in (-h, 0, h)]
    slope = (place(start + h) - place(start - h)) / (2 * h)
    total = 0.002 + mass * slope**2
    curve = (energy[0] - 2 * energy[1] + energy[2]) / h**2
    # 不是平衡點，因此折算慣量隨角度的改變也有影響。
    bend = (place(start + h) - 2 * place(start) + place(start - h)) / h**2
    torque = -(energy[2] - energy[0]) / (2 * h)
    expected = -curve / total - torque * 2 * mass * slope * bend / total**2
    assert system.a[1, 0] == pytest.approx(expected, rel=1e-4)
    assert np.ravel(system.b)[-1] == pytest.approx(1 / total, rel=1e-6)


def test_file_round_trip_gives_the_same_result():
    net, motor, link = drive(SIZES[3], load=0.7, friction=2.0, torque=0.5, zero="near")
    refs = [(motor, "w"), (link, "v2"), (link, "x2")]
    before = net.run(*refs, stop=1)
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=1), before)
