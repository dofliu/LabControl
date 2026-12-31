"""座標轉換。預期值由複數的空間向量與手算取得，不使用被測的算式。"""

import cmath
import math

import numpy as np
import pytest
from test_mechanical import LIBRARY, Net

from labcontrol.blocks.transforms import AbcToDq, DqToAbc, Rotation
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.signals import SignalError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model

EMPTY = np.zeros(0)
A = cmath.exp(2j * math.pi / 3)


def compute(block, *u):
    return block.outputs(0.0, u, EMPTY, EMPTY)


@pytest.mark.parametrize("multiple", [1.0, 4.0, -2.5])
def test_abc_to_dq_is_the_space_vector_seen_from_the_rotor(multiple):
    """d + jq = 2/3 (a + b e^{j120°} + c e^{j240°}) e^{−jθ}，零序是平均。"""
    rng = np.random.default_rng(1)
    block = AbcToDq("甲", {"multiple": multiple})
    for a, b, c, angle in rng.uniform(-20, 20, (200, 4)):
        d, q, zero = compute(block, a, b, c, angle)
        exact = 2 / 3 * (a + b * A + c * A**2) * cmath.exp(-1j * multiple * angle)
        assert complex(d, q) == pytest.approx(exact, abs=1e-12)
        assert zero == pytest.approx((a + b + c) / 3, abs=1e-13)


def test_dq_to_abc_projects_the_vector_on_each_phase():
    rng = np.random.default_rng(2)
    block = DqToAbc("甲", {"multiple": 3})
    for d, q, zero, angle in rng.uniform(-20, 20, (200, 4)):
        vector = complex(d, q) * cmath.exp(3j * angle)
        found = compute(block, d, q, zero, angle)
        exact = [(vector / A**k).real + zero for k in range(3)]
        assert found == pytest.approx(exact, abs=1e-12)


@pytest.mark.parametrize("shape", [(), (4,), (2, 3)])
def test_round_trips_return_the_same_values(shape):
    rng = np.random.default_rng(3)
    a, b, c, angle = rng.uniform(-300, 300, (4, *shape))
    params = {"multiple": 7}
    d, q, zero = compute(AbcToDq("甲", params), a, b, c, angle)
    for value, exact in zip(compute(DqToAbc("乙", params), d, q, zero, angle), (a, b, c),
                            strict=True):  # fmt: skip
        assert value == pytest.approx(exact, abs=1e-11)
        assert np.shape(value) == shape
    x, y = compute(Rotation("丙", {**params, "direction": "to_rotating"}), a, b, angle)
    assert np.hypot(x, y) == pytest.approx(np.hypot(a, b), rel=1e-12)
    back = compute(Rotation("丁", params), x, y, angle)
    assert back[0] == pytest.approx(a, abs=1e-11) and back[1] == pytest.approx(b, abs=1e-11)


def test_rotation_by_hand():
    """旋轉座標的 x 軸在 30°：它的單位向量在固定座標是 (cos 30°, sin 30°)。"""
    turn = Rotation("甲")
    half = math.sqrt(3) / 2
    assert compute(turn, 1.0, 0.0, math.pi / 6) == pytest.approx((half, 0.5), abs=1e-15)
    assert compute(turn, 0.0, 1.0, math.pi / 6) == pytest.approx((-0.5, half), abs=1e-15)
    back = Rotation("乙", {"direction": "to_rotating"})
    assert compute(back, half, 0.5, math.pi / 6) == pytest.approx((1.0, 0.0), abs=1e-15)


def test_power_is_three_halves_of_the_dq_product():
    """三相的瞬時功率 = 1.5 (vd id + vq iq) + 3 v0 i0。"""
    rng = np.random.default_rng(4)
    block = AbcToDq("甲")
    for angle in rng.uniform(-9, 9, 50):
        v, i = rng.uniform(-10, 10, (2, 3))
        (vd, vq, v0), (id_, iq, i0) = (compute(block, *x, angle) for x in (v, i))
        assert 1.5 * (vd * id_ + vq * iq) + 3 * v0 * i0 == pytest.approx(v @ i, abs=1e-11)


def three_phase(net, amplitude, hertz, lead=0.0):
    """b 落後 a 120 度，c 再落後 120 度；a 相是餘弦。"""
    names = []
    for k, name in enumerate("abc"):
        phase = Quantity(90 + lead - 120 * k, "deg")
        wave = {"amplitude": amplitude, "frequency": Quantity(hertz, "Hz"), "phase": phase}
        names.append((net.add("sources.sine", f"{name} 相", wave), "y"))
    return names


def test_balanced_waves_become_constants_in_a_simulation():
    """振幅 10 V、超前 30°，由同步的角度觀察：d = 10 cos 30°，q = 5。"""
    net = Net()
    a, b, c = three_phase(net, Quantity(10, "V"), 50, 30)
    angle = net.add("sources.ramp", "角度", {"slope": Quantity(25 * 2 * math.pi, "rad/s")})
    to_dq = net.add("math.abc_to_dq", "轉換", {"multiple": 2}, a=a, b=b, c=c, angle=(angle, "y"))
    back = net.add("math.dq_to_abc", "還原", {"multiple": 2}, d=(to_dq, "d"), q=(to_dq, "q"),
                   angle=(angle, "y"))  # fmt: skip
    refs = [(to_dq, "d"), (to_dq, "q"), (to_dq, "zero"), a, (back, "a"), c, (back, "c")]
    _, d, q, zero, *pairs = net.run(*refs, stop=0.05, step="0.001")
    assert d == pytest.approx(np.full(51, 10 * math.cos(math.pi / 6)), abs=1e-12)
    assert q == pytest.approx(np.full(51, 5.0), abs=1e-12)
    assert np.abs(zero).max() < 1e-13
    assert pairs[1] == pytest.approx(pairs[0], abs=1e-12)
    assert pairs[3] == pytest.approx(pairs[2], abs=1e-12)
    # 沒有接零序不是問題；單位由輸入推導。
    assert all(p.block_id == back for p in net.model.check().problems)
    units = {(s.ref.block_id, s.ref.port): s.port.unit for s in compile_model(net.model).signals}
    assert units[to_dq, "q"] == "V" and units[back, "b"] == "V"


def test_mixed_units_are_reported():
    net = Net()
    volt, amp = (net.add("sources.constant", u, {"value": Quantity(1, u)}) for u in "VA")
    net.add("math.rotation", "旋轉", x1=(volt, "y"), y1=(amp, "y"), angle=0.0)
    (problem,) = [p for p in net.model.check().problems if "必須相同" in str(p.error)]
    assert (problem.error.block, problem.error.port) == ("旋轉", "y1")


def test_shapes_broadcast_or_are_explained():
    block = AbcToDq("甲")
    assert block.output_shapes(((3,), (3,), (3,), ())) == ((3,),) * 3
    with pytest.raises(SignalError, match="維度|向量"):
        block.output_shapes(((3,), (2,), (3,), ()))


def test_parameters_can_be_changed_while_running():
    net = Net()
    turn = net.add("math.rotation", "旋轉", x1=1.0, y1=0.0, angle=math.pi / 6)
    change = {"direction": "to_rotating", "multiple": 2}
    _, x, y = net.run((turn, "x2"), (turn, "y2"), stop=1, step="1",
                      then=lambda s: s.tune(turn, change))  # fmt: skip
    assert (x[0], y[0]) == pytest.approx((math.sqrt(3) / 2, 0.5))
    assert (x[-1], y[-1]) == pytest.approx((0.5, -math.sqrt(3) / 2))


def test_marks_and_file_round_trip():
    marks = [
        [block.port_mark(p.name) for p in (*block.input_ports, *block.output_ports)]
        for block in (Rotation("甲"), AbcToDq("乙"), DqToAbc("丙"))
    ]
    assert marks == [
        ["x", "y", "θ", "x", "y"],
        ["a", "b", "c", "θ", "d", "q", "0"],
        ["d", "q", "0", "θ", "a", "b", "c"],
    ]
    net = Net()
    turn = net.add("math.rotation", "旋轉", {"direction": "to_rotating", "multiple": 5}, x1=1.0,
                   y1=2.0, angle=0.3)  # fmt: skip
    text = dump_model(net.model)
    before = net.run((turn, "x2"), (turn, "y2"), stop=1, step="1")
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run((turn, "x2"), (turn, "y2"), stop=1, step="1"), before)
