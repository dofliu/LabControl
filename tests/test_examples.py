"""examples/ 的範例：只由內建模組組成，結果和解析解、SciPy 或 python-control 比對。

比對用的物理參數另外寫在這裡，不由檔案讀取，因此檔案中的參數或接線有誤也會被發現。
"""

import contextlib
import csv
import io
import math
import re
from pathlib import Path

import control
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_discrete_are

from labcontrol import cli
from labcontrol.blocks.library import load_library
from labcontrol.core.hierarchy import is_structure
from labcontrol.core.modelfile import dump_model, load_model
from labcontrol.core.registry import BUILTIN
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
FOLDER = Path(__file__).parents[1] / "examples"
BASIC = Path(__file__).parent / "data" / "examples"  # 改寫前的範例
FILES = sorted(FOLDER.glob("*.lcmodel"))
NAMES = {
    "rc_circuit",
    "rlc_circuit",
    "mass_spring_damper",
    "dc_motor_speed",
    "motor_on_board",
    "sg90_position",
    "sg90_steps",
    "two_tank_level",
    "inverted_pendulum",
    "geared_motor",
    "temperature_control",
}


def simulate(name, changes=None, folder=FOLDER, **settings):
    """執行範例，回傳時間與「訊號名稱 → 數值」。

    ``changes`` 是「模組名稱 → 要改的參數」，子系統內的寫成「外層 › 內層」。
    """
    opened = load_model(folder / f"{name}.lcmodel", LIBRARY)
    model, s = opened.model, opened.settings
    ids = {node.name: node.id for node in model.nodes}
    for block, params in (changes or {}).items():
        outer, _, name = block.partition(" › ")
        if name:
            inner = model.inner(ids[outer])
            inner.set_params(next(n.id for n in inner.nodes if n.name == name), params)
            model.set_inner(ids[outer], inner)
        else:
            model.set_params(ids[outer], params)
    options = {"solver": s.solver, "step": s.step, "rtol": s.rtol, "atol": s.atol, **settings}
    stop = options.pop("stop_time", s.stop_time)
    with Simulation(compile_model(model), **options) as simulation:
        simulation.run(stop)
    record = simulation.result["示波器"]
    return record.time, {series.name: series.values for series in record.series}


# --- 檔案 ---


def test_every_example_is_covered():
    assert {path.stem for path in FILES} == NAMES


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_file_uses_only_builtin_blocks_and_has_no_problems(path):
    opened = load_model(path, LIBRARY)
    assert not opened.model.check().problems  # 單位都能推導，因此也沒有提示
    assert opened.upgraded_from is None
    types = {node.type_id for _, _, node in opened.model.walk() if not is_structure(node.block)}
    assert {LIBRARY.source(type_id) for type_id in types} == {BUILTIN}
    assert not opened.model.pending_code  # 不用自訂程式碼補模組庫的不足
    # 內容是標準排版，之後以軟體修改時 git 只會顯示真正的差異。
    text = path.read_text(encoding="utf-8")
    version = re.compile(r'"app_version": "[^"]*"')
    assert version.sub("", dump_model(opened.model, opened.settings)) == version.sub("", text)


# 各示波器訊號由參數推導得到的單位；「-」是係數沒有記錄單位，因此不知道。
UNITS = {
    "dc_motor_speed": "rad/s rad/s - A N*m",
    "geared_motor": "rad/s A rad/s rad N*m",
    "inverted_pendulum": "m m 1",
    "mass_spring_damper": "N m m/s",
    "motor_on_board": "rad/s - - N*m",
    "rc_circuit": "V V A",
    "rlc_circuit": "V V A",
    "sg90_position": "rad",
    "sg90_steps": "rad",
    "temperature_control": "K K W A",
    "two_tank_level": "m m m",
}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_command_line_gives_the_same_result_as_python(path, tmp_path, capsys):
    assert cli.main(["check", str(path)]) == 0
    assert cli.main(["run", str(path), "-o", str(tmp_path)]) == 0
    assert "錯誤" not in capsys.readouterr().out
    with open(tmp_path / f"{path.stem}-示波器.csv", encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    time, signals = simulate(path.stem)
    known = UNITS[path.stem].split()
    units = [f" [{unit}]" if unit != "-" else "" for unit in known]
    assert header == ["時間 [s]", *map(str.__add__, signals, units)]
    np.testing.assert_array_equal(np.array(rows, float), np.column_stack([time, *signals.values()]))


def test_readme_example_and_listing():
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    assert {name for name in NAMES if f"{name}.lcmodel" in text} == NAMES
    code, expected = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", text, re.S).groups()
    output = io.StringIO()
    with contextlib.chdir(FOLDER.parent), contextlib.redirect_stdout(output):
        exec(compile(code, "README", "exec"), {"__name__": "example"})
    assert output.getvalue() == expected


# --- 電路與機械：解析解 ---

# 檔案的設定（rk4），以及同一檔案改用變步長求解器。
SOLVERS = [
    {},
    {"solver": "rk45", "rtol": 1e-9, "atol": 1e-12},
    {"solver": "dop853", "rtol": 1e-9, "atol": 1e-12},
    {"solver": "radau", "rtol": 1e-8, "atol": 1e-11},
]
solvers = pytest.mark.parametrize("settings", SOLVERS, ids=["file", "rk45", "dop853", "radau"])


def second_order(t, wn, zeta):
    """單位步階響應 1/(s²/wn² + 2ζs/wn + 1) 與它的微分；欠阻尼，t < 0 時為 0。"""
    t = np.maximum(t, 0)
    wd = wn * np.sqrt(1 - zeta**2)
    decay = np.exp(-zeta * wn * t)
    y = 1 - decay * (np.cos(wd * t) + zeta * wn / wd * np.sin(wd * t))
    return y, decay * wn**2 / wd * np.sin(wd * t)


@solvers
def test_rc_circuit_step_response(settings):
    volts, ohms, farads, start = 5, 1e3, 10e-6, 0.01
    t, y = simulate("rc_circuit", **settings)
    expected = volts * -np.expm1(-np.maximum(t - start, 0) / (ohms * farads))
    source = np.where(t >= start, volts, 0)
    np.testing.assert_allclose(y["電容電壓"], expected, rtol=0, atol=volts * 1e-8)
    np.testing.assert_allclose(y["電流"], (source - expected) / ohms, rtol=0, atol=5e-3 * 1e-8)


@solvers
def test_rlc_circuit_step_response(settings):
    volts, ohms, henries, farads, start = 5, 4, 10e-3, 100e-6, 0.01
    wn = 1 / np.sqrt(henries * farads)
    t, found = simulate("rlc_circuit", **settings)
    y, slope = second_order(t - start, wn, ohms * farads * wn / 2)
    np.testing.assert_allclose(found["電容電壓"], volts * y, rtol=0, atol=volts * 1e-6)
    np.testing.assert_allclose(found["電流"], volts * farads * slope, rtol=0, atol=0.5 * 1e-6)


@solvers
def test_mass_spring_damper_step_response(settings):
    force, mass, damping, stiffness, start = 10, 1, 2, 100, 0.5
    wn = np.sqrt(stiffness / mass)
    t, found = simulate("mass_spring_damper", **settings)
    y, slope = second_order(t - start, wn, damping / (2 * np.sqrt(stiffness * mass)))
    np.testing.assert_allclose(found["滑車：位置"], force / stiffness * y, rtol=0, atol=0.1 * 1e-7)
    np.testing.assert_allclose(found["滑車：速度"], force / stiffness * slope, rtol=0, atol=1e-7)


@pytest.mark.parametrize("hertz", [0.2, 1.0, 10 / (2 * np.pi), 2.0, 5.0])
def test_mass_spring_damper_frequency_response(hertz):
    """只加正弦力，暫態衰減到 e^-20 以下後，振幅與相位和 1/(ms² + cs + k) 比對（含共振附近）。"""
    changes = {"步階力": {"final_value": 0}, "正弦力": {"amplitude": 1, "frequency": hertz}}
    t, found = simulate("mass_spring_damper", changes, step="0.005", stop_time="25")
    late = t >= 20
    angle = 2 * np.pi * hertz * t[late]
    basis = np.column_stack([np.sin(angle), np.cos(angle)])
    real, imaginary = np.linalg.lstsq(basis, found["滑車：位置"][late], rcond=None)[0]
    s = 2j * np.pi * hertz
    expected = 1 / (s**2 + 2 * s + 100)
    assert abs(real + 1j * imaginary - expected) < 1e-5 * abs(expected)


@solvers
def test_mass_spring_damper_matches_the_basic_blocks(settings):
    """機械元件和先前以加減、增益、除法與積分組成的寫法，結果相同。"""
    _, found = simulate("mass_spring_damper", **settings)
    _, expected = simulate("mass_spring_damper_basic", folder=BASIC, **settings)
    for name, before in (("滑車：位置", "位移"), ("滑車：速度", "速度"), ("外力", "外力")):
        np.testing.assert_allclose(found[name], expected[before], rtol=0, atol=1e-12)


# --- 直流馬達速度控制 ---

R, L, K, J, B = 2.0, 1e-3, 0.05, 5e-5, 1e-5
KP, KI, H, VOLTS = 0.2, 5.0, 1e-3, 24.0
# 狀態是 [電流, 轉速]，輸入是 [電壓, 負載轉矩]。
A = np.array([[-R / L, -K / L], [K / J, -B / J]])
INPUT = np.array([[1 / L, 0], [0, -1 / J]])
PRECISE = {"solver": "dop853", "step": "0.001", "rtol": 1e-10, "atol": 1e-12}


def motor(anti_windup, tracking=1.0, limit=VOLTS, count=601, target=lambda k: 200):
    """逐一取樣週期計算：週期內電壓與負載不變，受控體用矩陣指數得到精確解。

    ``target`` 是第 k 個取樣時刻的目標轉速，由 20 ms 起作用。
    """
    both = expm(H * np.block([[A, INPUT], [np.zeros((2, 4))]]))
    x, integral, rows = np.zeros(2), 0.0, []
    for k in range(count):
        error = (target(k) if k >= 20 else 0) - x[1]
        load = 0.1 if k >= 350 else 0
        raw = KP * error + integral
        volts = min(max(raw, -limit), limit)
        rows.append((volts, *x))
        rate = KI * error
        if anti_windup == "back_calculation":
            rate += (volts - raw) / tracking
        outward = (raw >= limit and error > 0) or (raw <= -limit and error < 0)
        if not (anti_windup == "clamping" and outward):
            integral += H * rate
        x = both[:2, :2] @ x + both[:2, 2:] @ (volts, load)
    return np.array(rows).T


def assert_motor(signals, expected, scale=1.0, every=1):
    volts, current, speed = expected
    for name, values, tolerance in (
        ("速度控制器", volts, 24),
        ("電流", current, 12),
        ("轉速", speed, 200),
    ):
        np.testing.assert_allclose(
            signals[name][::every], values, rtol=0, atol=tolerance * scale, err_msg=name
        )


def test_motor_file_matches_exact_sampled_solution():
    _, found = simulate("dc_motor_speed")
    assert_motor(found, motor("clamping"), 1e-5, every=10)
    assert found["速度控制器"].max() == VOLTS  # 確實有飽和


@pytest.mark.parametrize("anti_windup", ["clamping", "back_calculation", "none"])
def test_motor_anti_windup_matches_exact_sampled_solution(anti_windup):
    changes = {"速度控制器": {"anti_windup": anti_windup, "tracking_time": 0.04}}
    _, found = simulate("dc_motor_speed", changes, **PRECISE)
    assert_motor(found, motor(anti_windup, 0.04), 1e-8)


def test_motor_without_limit_matches_python_control():
    _, found = simulate("dc_motor_speed", {"速度控制器": {"limit": "none"}}, **PRECISE)
    plant = control.c2d(control.ss(A, INPUT, np.eye(2), 0), H, "zoh")
    controller = control.tf([KP, KI * H - KP], [1, -1], H)
    loop = control.interconnect(
        [
            control.ss(plant, name="plant", inputs=["v", "load"], outputs=["i", "w"]),
            control.ss(controller, name="pi", inputs="e", outputs="v"),
            control.summing_junction(["r", "-w"], "e"),
        ],
        inputs=["r", "load"],
        outputs=["v", "i", "w"],
    )
    time = np.arange(601) * H
    k = np.arange(601)
    inputs = np.array([np.where(k >= 20, 200.0, 0), np.where(k >= 350, 0.1, 0)])
    assert_motor(found, control.forced_response(loop, time, inputs).outputs, 1e-8)


def test_motor_recovers_from_load_and_windup_makes_overshoot_larger():
    _, found = simulate("dc_motor_speed", stop_time="1.2")
    # 穩態由靜力平衡手算：轉矩等於負載加摩擦，電壓等於電阻壓降加反電動勢。
    current = (0.1 + B * 200) / K
    assert found["轉速"][-1] == pytest.approx(200, abs=0.01)
    assert found["電流"][-1] == pytest.approx(current, rel=1e-3)
    assert found["速度控制器"][-1] == pytest.approx(R * current + K * 200, rel=1e-3)

    t, windup = simulate("dc_motor_speed", {"速度控制器": {"anti_windup": "none"}}, stop_time="1.2")
    before = t < 0.35
    assert found["轉速"][before].max() < windup["轉速"][before].max() - 1


def test_motor_on_board_matches_exact_sampled_solution():
    """忽略電感的馬達是一階系統，每個取樣週期內電壓與負載不變，因此有精確解。"""
    ohms, torque, inertia, friction, h = 2, 0.05, 5e-4, 1e-5, 0.02
    pole = (ohms * friction + torque**2) / (ohms * inertia)
    decay = np.exp(-pole * h)
    speed = integral = 0.0
    rows = []
    for k in range(251):
        error = (200 if k >= 10 else 0) - speed
        raw = 0.2 * error + integral
        volts = min(max(raw, -24), 24)
        rows.append((speed, volts))
        if raw == volts or raw * error < 0:
            integral += h * 0.5 * error
        drive = torque * volts - ohms * (0.1 if k >= 125 else 0)
        final = drive / (ohms * inertia) / pole
        speed = final + (speed - final) * decay
    expected = np.array(rows)
    assert expected[:, 1].max() == 24  # 確實有飽和
    t, found = simulate("motor_on_board")
    np.testing.assert_allclose(t[::4], np.arange(251) * h, rtol=0, atol=1e-12)
    np.testing.assert_allclose(found["轉速"][::4], expected[:, 0], rtol=0, atol=2e-7)
    np.testing.assert_allclose(found["轉速控制器 › PI"][::4], expected[:, 1], rtol=0, atol=1e-7)


@solvers
def test_sg90_moves_at_the_calculated_times(settings):
    """每 20 ms 更新一次；1900 µs 對應 180°，因此 475 µs 是 45°，8 µs 小於死區。"""
    t, found = simulate("sg90_position", **settings)
    # 0.11 s 改變、0.12 s 讀到，45° 需要 75 ms；0.91 s 改變、0.92 s 讀到，90° 需要 150 ms。
    expected = np.interp(t, [0.12, 0.195, 0.92, 1.07], np.radians([0, 45, 45, -45]))
    np.testing.assert_allclose(found["SG90"], expected, rtol=0, atol=1e-9)


@solvers
def test_sg90_steps_wait_for_the_next_update(settings):
    """每 1.007 s 在 1000 與 2000 us 之間改變，下一次 20 ms 的更新才開始轉，每秒 600 度。"""
    t, found = simulate("sg90_steps", **settings)
    low, high = (180 * (pulse - 1450) / 1900 for pulse in (1000, 2000))
    moves = (high - low) / 600
    times, angles = [0.0, moves], [low, high]
    for k in range(1, 10):
        start = math.ceil(k * 1007 / 20) * 0.02
        times += [start, start + moves]
        angles += [low, high][:: -1 if k % 2 else 1]
    # 檔案中的初始角度取到小數第 4 位。
    expected = np.interp(t, times, np.radians(angles))
    np.testing.assert_allclose(found["SG90"], expected, rtol=0, atol=2e-6)


# --- 雙水槽液位控制 ---

# 兩個水槽的截面積、連通管與出口的流量係數、泵的最大流量、控制器的週期；另外的用水由 3000 s 開始。
AREA, PIPE, OUTLET, PUMP, PERIOD = 0.02, 2.5e-4, 2e-4, 2e-4, 1.0
DEMAND = 2e-5


def tank_levels(kp, ki, target, count=4001):
    """非線性的雙水槽由空的開始，每個取樣週期另以 SciPy 積分；傳回進水量、上游與下游水位。"""

    def root(value):
        return math.copysign(math.sqrt(abs(value)), value)

    def rates(_, h, inflow, demand):
        between = PIPE * root(h[0] - h[1])
        return (inflow - between) / AREA, (between - OUTLET * root(h[1]) - demand) / AREA

    x, integral, found = np.zeros(2), 0.0, []
    for k in range(count):
        error = (target if k >= 1500 else 0.25) - x[1]
        raw = kp * error + integral
        inflow = min(max(raw, 0), PUMP)
        found.append((inflow, *x))
        if not ((raw >= PUMP and error > 0) or (raw <= 0 and error < 0)):
            integral += PERIOD * ki * error
        inputs = (inflow, DEMAND if k >= 3000 else 0)
        options = {"method": "DOP853", "rtol": 1e-9, "atol": 1e-12, "args": inputs}
        x = solve_ivp(rates, (0, PERIOD), x, **options).y[:, -1]
    return np.array(found).T


@pytest.mark.parametrize(
    ("kp", "ki", "target", "saturated"), [(5e-4, 5e-6, 0.3, False), (1.1e-3, 5e-6, 0.4, True)]
)
def test_two_tanks_match_an_independent_integration(kp, ki, target, saturated):
    """檔案的內容，以及進水量到達上限的情形；步長減半後和 SciPy 的差距跟著變小。

    空水槽的流量對水位差的斜率是無限大，誤差集中在開始時，因此比一般的 RK4 大。
    """
    changes = {"水位控制器": {"kp": kp, "ki": ki}, "目標水位": {"final_value": target}}
    expected = tank_levels(kp, ki, target)
    assert (expected[0].max() == PUMP) == saturated
    worst = []
    for step, every, tolerance in (("0.5", 2, 2e-5), ("0.25", 4, 8e-6)):
        _, found = simulate("two_tank_level", changes if saturated else None, step=step)
        errors = [
            abs(found[name][::every] - values).max()
            for name, values in zip(("上游水位", "下游水位"), expected[1:], strict=True)
        ]
        worst.append(max(errors))
        assert worst[-1] < tolerance
    assert worst[1] < worst[0] / 2


def test_two_tanks_settle_at_the_hand_calculated_levels():
    """穩態時進水量等於出口流量加另外的用水，連通管的流量等於進水量。"""
    _, found = simulate("two_tank_level", stop_time="8000")
    inflow = OUTLET * math.sqrt(0.3) + DEMAND
    assert found["下游水位"][-1] == pytest.approx(0.3, abs=1e-6)
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    assert f"注水時水位最高到 {found['下游水位'][:3000].max():.2f} m" in text
    assert f"上游的水位最高到 {found['上游水位'].max():.2f} m" in text
    assert found["上游水位"][-1] == pytest.approx(0.3 + (inflow / PIPE) ** 2, abs=1e-5)


# --- 倒單擺 ---

# 推車與球的質量、擺長、推車的摩擦、推力上限與控制器的週期；外力由 5 s 開始。
CART, BALL, ROD, RUB, PUSH, SAMPLE = 0.5, 0.2, 0.3, 0.1, 10.0, 0.01
GRAVITY, WIND = 9.81, 0.5
MEASURED = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0]])  # 只量測位置與角度


def pendulum_matrices():
    """直立附近的線性模型，以零階保持離散化；狀態是位置、速度、角度、角速度。"""
    a = np.array(
        [
            [0, 1, 0, 0],
            [0, -RUB / CART, -BALL * GRAVITY / CART, 0],
            [0, 0, 0, 1],
            [0, RUB / (CART * ROD), (CART + BALL) * GRAVITY / (CART * ROD), 0],
        ]
    )
    b = np.array([[0], [1 / CART], [0], [-1 / (CART * ROD)]])
    both = expm(SAMPLE * np.block([[a, b], [np.zeros((1, 5))]]))
    return a, b, both[:4, :4], both[:4, 4:]


def least_cost(a, b, q, r):
    """離散 LQR 的增益，由黎卡提方程式計算。"""
    p = solve_discrete_are(a, b, q, r)
    return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)


def pendulum_motion(gain, estimate, start, *, reference=0.0, integral=0.0, count=1001):
    """非線性的倒單擺，每個取樣週期另以 SciPy 積分；傳回推力與四個狀態，倒下後停止。"""

    def rates(_, x, force):
        _, v, q, w = x
        s, c = math.sin(q), math.cos(q)
        # 水平方向與擺的運動方程式，直接解聯立方程式，不使用模型檔中整理過的算式
        mass = [[CART + BALL, BALL * ROD * c], [c, ROD]]
        a, spin = np.linalg.solve(mass, [force - RUB * v + BALL * ROD * w * w * s, GRAVITY * s])
        return v, a, w, spin

    _, _, a, b = pendulum_matrices()
    gain, estimate = np.asarray(gain), np.asarray(estimate)
    x, guess, total, found = np.array([0, 0, start, 0.0]), np.zeros(4), 0.0, []
    for k in range(count):
        if abs(x[2]) > 1.5:
            break
        target, wind = 0.1 if k >= 100 else 0, WIND if k >= 500 else 0
        now = guess + estimate @ (MEASURED @ (x - guess))
        raw = float(-gain @ now + reference * target + integral * total)
        force = min(max(raw, -PUSH), PUSH)
        found.append((force, *x))
        error = target - x[0]
        if not (raw != force and raw * integral * error > 0):
            total += SAMPLE * error
        guess = a @ now + b[:, 0] * force
        options = {"method": "DOP853", "rtol": 1e-10, "atol": 1e-12, "args": (force + wind,)}
        x = solve_ivp(rates, (0, SAMPLE), x, **options).y[:, -1]
    return np.array(found).T


def test_pendulum_file_holds_the_described_design():
    """檔案中的增益：權重 25、0、100、0 與 0.01 的 LQR，估計誤差的極點 -10 到 -13 rad/s。"""
    model = load_model(FOLDER / "inverted_pendulum.lcmodel", LIBRARY).model
    params = {node.name: node.params for node in model.nodes}
    control, observer = params["狀態回授"], params["狀態估計"]
    _, _, a, b = pendulum_matrices()
    gain = least_cost(a, b, np.diag([25.0, 0, 100, 0]), np.array([[0.01]]))
    np.testing.assert_allclose(control["gain"], gain, rtol=1e-7)
    np.testing.assert_allclose(
        control["reference_gain"], gain[:, :1], rtol=1e-7
    )  # 推車停下時推力是 0
    assert (control["lower"], control["upper"]) == (-PUSH, PUSH)
    np.testing.assert_allclose(observer["a"], a, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(observer["b"], b, rtol=1e-8)
    left = np.eye(4) - np.array(observer["gain"]) @ MEASURED
    poles = np.log(np.sort(np.linalg.eigvals(a @ left).real)) / SAMPLE
    np.testing.assert_allclose(poles, [-13, -12, -11, -10], rtol=1e-4)


@pytest.mark.parametrize("start", [0.05, 0.3])
def test_pendulum_matches_an_independent_integration(start):
    """小角度，以及推力到達上限的情形；縮小步長後和 SciPy 的差距跟著變小。"""
    model = load_model(FOLDER / "inverted_pendulum.lcmodel", LIBRARY).model
    params = {node.name: node.params for node in model.nodes}
    gain = params["狀態回授"]["gain"][0]
    expected = pendulum_motion(gain, params["狀態估計"]["gain"], start, reference=gain[0])
    assert (abs(expected[0]).max() == PUSH) == (start == 0.3)
    worst = []
    for step, every in (("0.01", 1), ("0.002", 5)):
        changes = {"倒單擺 › 角度": {"initial_value": start}}
        _, found = simulate("inverted_pendulum", changes, step=step)
        gaps = (
            found["倒單擺 › 位置"][::every] - expected[1],
            found["倒單擺 › 角度"][::every] - expected[3],
        )
        worst.append(max(abs(gap).max() for gap in gaps))
    assert worst[1] < 1e-8 and worst[1] < worst[0] / 10


def test_falling_pendulum_keeps_its_momentum_and_energy():
    """沒有控制、外力與摩擦時：總動量維持 0，因此質心的水平位置不變；總能量也不變。"""
    changes = {
        "狀態回授": {"gain": [[0, 0, 0, 0]], "reference_gain": 0},
        "外力": {"final_value": 0},
        "倒單擺 › 摩擦力": {"gain": 0},
    }
    t, found = simulate("inverted_pendulum", changes, step="0.001", stop_time="3")
    place, angle = found["倒單擺 › 位置"], found["倒單擺 › 角度"]
    assert angle.max() > 6  # 確實倒下並擺到另一側
    center = (CART + BALL) * place + BALL * ROD * np.sin(angle)
    np.testing.assert_allclose(center, center[0], rtol=0, atol=1e-9)
    v, w = np.gradient(place, t, edge_order=2), np.gradient(angle, t, edge_order=2)
    kinetic = (CART + BALL) * v**2 / 2 + BALL * ROD * v * w * np.cos(angle)
    energy = kinetic + BALL * (ROD * w) ** 2 / 2 + BALL * GRAVITY * ROD * np.cos(angle)
    np.testing.assert_allclose(energy, energy[0], rtol=0, atol=2e-4)


# --- 直流馬達經減速機帶動轉盤 ---

# 資料手冊的數值（來源見 examples/README.md）；齒輪的慣量已在輸入側，因此和轉子相加。
GEARED = {
    "volts": 12.0,
    "ohms": 2.18,
    "henries": 0.24e-3,
    "constant": 23.4e-3,
    "rotor": (10.3 + 0.8) * 1e-7,
    "static": 1e-3,
    "friction": 23.4e-3 * 0.026,  # 無載電流 26 mA
    "ratio": 138 / 5,
    "efficiency": 0.75,
    "table": 0.002,
    "torque": 0.5,
}
POWER_ON, CUTTING = 0.02, 0.25


def geared_steady(**changes):
    """加上阻力後的穩態，由力矩與電壓平衡手算：輸出軸轉速 (rpm) 與電流 (A)。"""
    p = GEARED | changes
    current = (p["torque"] / p["ratio"] / p["efficiency"] + p["friction"]) / p["constant"]
    speed = (p["volts"] - p["ohms"] * current) / p["constant"]
    return speed / p["ratio"] * 30 / np.pi, current


def geared_motion(times, **changes):
    """以 SciPy 分三段積分：電流推不動轉子、空轉起動、加上阻力；傳回電流與馬達轉速。"""
    p = GEARED | changes
    k, inertia = p["constant"], p["rotor"] + p["table"] / p["ratio"] ** 2

    def rates(_, x, moving, torque):
        i, w = x
        slope = (p["volts"] - p["ohms"] * i - k * w) / p["henries"]
        resisting = p["friction"] + torque / p["ratio"] / p["efficiency"]
        return slope, (k * i - resisting) / inertia if moving else 0.0

    def slips(_, x, *__):
        return k * x[0] - p["static"]

    slips.terminal = True
    found = np.zeros((2, len(times)))
    x, start = np.zeros(2), POWER_ON
    for stop, *phase in ((CUTTING, False, 0.0), (CUTTING, True, 0.0), (1.0, True, p["torque"])):
        solution = solve_ivp(
            rates,
            (start, stop),
            x,
            method="DOP853",
            args=phase,
            events=None if phase[0] else slips,
            dense_output=True,
            max_step=2e-4,  # 中間時刻的內插也要夠準確
            rtol=1e-11,
            atol=1e-13,
        )
        inside = (times >= start) & (times <= solution.t[-1])
        found[:, inside] = solution.sol(times[inside])
        x, start = solution.y[:, -1], solution.t[-1]
    return found


@pytest.mark.parametrize(
    "settings, tolerance",
    [
        ({}, 4e-3),  # 步長 0.1 ms 接近電氣時間常數 0.11 ms，起動時的誤差最大
        ({"solver": "rk45", "rtol": 1e-9, "atol": 1e-12}, 1e-8),
        ({"solver": "radau", "rtol": 1e-8, "atol": 1e-11}, 1e-7),
    ],
    ids=["file", "rk45", "radau"],
)
def test_geared_motor_matches_scipy(settings, tolerance):
    t, found = simulate("geared_motor", **settings)
    current, speed = geared_motion(t)
    np.testing.assert_allclose(found["馬達：電流"], current, rtol=0, atol=5.5 * tolerance)
    np.testing.assert_allclose(found["馬達：角速度"], speed, rtol=0, atol=510 * tolerance)
    np.testing.assert_allclose(
        found["減速機：輸出角速度"], speed / 27.6, rtol=0, atol=510 / 27.6 * tolerance
    )
    rpm, amperes = geared_steady()
    assert found["減速機：輸出角速度"][-1] * 30 / np.pi == pytest.approx(rpm, rel=1e-5)
    assert found["馬達：電流"][-1] == pytest.approx(amperes, rel=1e-5)


def test_geared_motor_agrees_with_the_rest_of_the_datasheet():
    """沒有用來建立模型的三個項目：無載轉速 4860 rpm、起動電流 5500 mA、堵轉力矩 129 mNm。"""
    motor_only = {"減速機": {"ratio": 1e4}, "加工阻力": {"final_value": 0}}
    _, found = simulate("geared_motor", motor_only)
    assert found["馬達：角速度"][-1] * 30 / np.pi == pytest.approx(4860, rel=0.005)
    assert found["馬達：電流"][-1] == pytest.approx(0.026, rel=1e-3)
    stuck = {"馬達": {"static": 1.0}}  # 靜摩擦大到轉不動
    _, found = simulate("geared_motor", stuck, stop_time="0.2")
    assert np.all(found["馬達：角速度"] == 0)
    assert found["馬達：電流"][-1] == pytest.approx(5.5, rel=0.002)
    assert found["馬達：電流"][-1] * GEARED["constant"] == pytest.approx(0.129, rel=0.005)


# --- 加熱塊的遲滯溫度控制 ---

# 來源見 examples/README.md；溫度以 °C 計算。
HEATED = {
    "watts": 25.0,
    "mass": 2700 * 0.1 * 0.05 * 0.015,
    "specific_heat": 896.0,
    "coefficient": 10.0,
    "area": 2 * (0.1 * 0.05 + 0.1 * 0.015 + 0.05 * 0.015),
    "room": 25.0,
    "lower": 59.5,
    "upper": 60.5,
    "delay": 10,
    "bias": 0.0,
    "step": 0.0625,
}


def heated_block(seconds=1200, **changes):
    """每秒取樣一次：兩次取樣之間的熱流固定，溫度是指數函數；傳回溫度、讀值與開關。"""
    p = HEATED | changes
    loss = p["coefficient"] * p["area"]
    decay = math.exp(-loss / (p["mass"] * p["specific_heat"]))
    actual, reading, heating = [p["room"]], [], []
    on = True
    for k in range(seconds + 1):
        seen = actual[max(k - p["delay"], 0)] + p["bias"]
        reading.append(math.floor(seen / p["step"] + 0.5) * p["step"])
        on = reading[-1] <= p["lower"] or (on and reading[-1] < p["upper"])
        heating.append(on)
        final = p["room"] + p["watts"] * on / loss
        actual.append(final + (actual[-1] - final) * decay)
    return np.array(actual[:-1]), np.array(reading), np.array(heating)


@pytest.mark.parametrize("settings", SOLVERS + [{"solver": "radau", "rtol": 1e-9, "atol": 1e-9}])
def test_temperature_control_matches_the_exact_solution(settings):
    t, found = simulate("temperature_control", **settings)
    whole = np.isin(t, np.arange(1201))
    assert np.count_nonzero(whole) == 1201
    actual, reading, heating = heated_block()
    assert np.count_nonzero(np.diff(heating)) >= 8  # 確實來回切換
    np.testing.assert_allclose(found["鋁塊"][whole] - 273.15, actual, rtol=0, atol=1e-5)
    np.testing.assert_allclose(found["溫度感測器"][whole] - 273.15, reading, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(found["加熱器：熱流"][whole], 25.0 * heating)
    np.testing.assert_allclose(found["加熱器：電流"][whole], 25 / 12 * heating, rtol=1e-12)


def test_temperature_control_matches_scipy():
    """由 SciPy 積分熱平衡式，不使用指數解。"""
    _, found = simulate("temperature_control")
    p, heating = HEATED, heated_block()[2]
    capacity, now = p["mass"] * p["specific_heat"], p["room"]
    edges = [0, *(np.flatnonzero(np.diff(heating)) + 1), 1200]
    for start, stop in zip(edges, edges[1:], strict=False):
        solution = solve_ivp(
            lambda _, x, heat: (heat - p["coefficient"] * p["area"] * (x - p["room"])) / capacity,
            (start, stop),
            [now],
            t_eval=np.arange(start, stop + 1),
            args=(p["watts"] * heating[start],),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            found["鋁塊"][start : stop + 1] - 273.15, solution.y[0], rtol=0, atol=1e-7
        )
        now = solution.y[0, -1]


def test_heated_block_is_first_order_plus_delay():
    """門檻高到不會關閉時，讀值是一階加延遲的步階響應。"""
    changes = {"溫控開關": {"upper": 1000.0}, "溫度感測器": {"resolution": 0.0}}
    t, found = simulate("temperature_control", changes, stop_time="6000")
    p = HEATED
    loss = p["coefficient"] * p["area"]
    tau = p["mass"] * p["specific_heat"] / loss
    exact = p["room"] + p["watts"] / loss * -np.expm1(-np.maximum(t - p["delay"], 0) / tau)
    np.testing.assert_allclose(found["溫度感測器"] - 273.15, exact, rtol=0, atol=1e-7)
    assert exact[-1] > 190  # 已經接近穩態的 197.4 °C


def relay_range(**changes):
    """連續量測時，一階加延遲的遲滯控制的最高與最低溫度：越過門檻後，原本的動作再持續一段延遲。"""
    p = HEATED | changes
    loss = p["coefficient"] * p["area"]
    late = -math.expm1(-p["delay"] * loss / (p["mass"] * p["specific_heat"]))
    hottest = p["room"] + p["watts"] / loss
    return (
        p["upper"] + (hottest - p["upper"]) * late,
        p["lower"] - (p["lower"] - p["room"]) * late,
    )


def test_fast_sampling_approaches_the_relay_formula():
    fine = {"溫度感測器": {"resolution": 0.0, "period": 0.01}}
    t, found = simulate("temperature_control", fine, step="0.01")
    actual = found["鋁塊"] - 273.15
    high, low = relay_range()
    # 最多晚一個取樣週期才切換，因此只會多出這段時間的升溫或降溫
    assert high <= actual.max() <= high + 0.14 * 0.01
    assert low - 0.03 * 0.01 <= actual[t > 400].min() <= low
