"""雜訊訊號源與感測器的共同特性。

預期值由手算、統計的抽樣誤差或 SciPy 取得，不使用被測的算式。統計的檢查使用固定的種子，
界限是 4 到 5 倍的標準誤差，換種子時幾乎一定仍然成立。"""

import math

import numpy as np
import pytest
from scipy import stats
from scipy.signal import welch
from test_mechanical import LIBRARY, Net

from labcontrol.blocks.noise import NoiseSequence
from labcontrol.blocks.sensors import SensorCharacteristics
from labcontrol.blocks.sources import Noise
from labcontrol.core.block import InitContext
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity, Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.linearization import linearize, operating_point
from labcontrol.engine.simulation import Simulation

NOISE, SENSOR = "sources.noise", "sensors.characteristics"
# 名稱「雜訊」、種子 0 的第 0、1、255、256 與 10⁹ 個數值。
FIXED = [-0.014401936094854245, -0.19565975550903336, 0.04867694028435132]
FIXED += [-0.07554270799524263, -1.5038161966657553]
Q = Quantity


def noise(count, name="雜訊", **params):
    """每次取樣一筆，共 ``count`` 筆。"""
    period = params.setdefault("period", 0.01)
    net = Net()
    block = net.add(NOISE, name, params)
    return net.run((block, "y"), stop=repr(period * (count - 1)), step=repr(period))[1]


def readings(source, stop, *, step="0.01", outputs=("y",), kind="sources.ramp", **params):
    """訊號源接到感測器，回傳時刻、真實值與感測器的輸出。"""
    net = Net()
    true = net.add(kind, "真實", source)
    params.setdefault("period", 0.01)
    block = net.add(SENSOR, "感測器", params, u=(true, "y"))
    return net.run((true, "y"), *((block, x) for x in outputs), stop=stop, step=step)


def warnings(net):
    return [str(p.error) for p in net.model.check().problems if p.severity is Severity.WARNING]


# --- 可以重現 ---


def test_the_sequence_is_fixed_forever():
    """寫死的數值：升級 NumPy 或更動程式後，使用者舊的模型檔仍得到相同的雜訊。"""
    raw = NoiseSequence("雜訊", 0)
    assert [raw[k] for k in (0, 1, 255, 256, 10**9)] == pytest.approx(FIXED, rel=1e-12)


def test_same_seed_repeats_and_other_seeds_or_names_differ():
    first = noise(500, seed=3)
    assert np.array_equal(first, noise(500, seed=3))
    for other in (noise(500, seed=4), noise(500, "雜訊 2", seed=3)):
        assert abs(np.corrcoef(first, other)[0, 1]) < 5 / math.sqrt(500)


def test_values_can_be_read_in_any_order():
    ahead, mixed = NoiseSequence("甲", 5), NoiseSequence("甲", 5)
    values = [ahead[k] for k in range(1000)]
    for k in np.random.default_rng(1).permutation(1000):
        assert mixed[int(k)] == values[k]
    assert len(set(values)) == 1000  # 各段沒有重複


def test_restarting_and_solvers_do_not_change_the_noise():
    net = Net()
    block = net.add(NOISE, "雜訊", {"period": 0.02, "offset": 0.01})
    net.add("continuous.integrator", "積分", u=(block, "y"))
    results = []
    for solver, step in (("rk4", "0.01"), ("rk4", "0.005"), ("rk45", "0.01"), ("radau", "0.01")):
        t, y = net.run((block, "y"), stop=1, step=step, solver=solver)
        results.append({round(a, 9): b for a, b in zip(t, y, strict=True)})
    for other in results[1:]:
        assert all(other[t] == y for t, y in results[0].items())
    # 0.01 s 起每 0.02 s 改變一次；時刻 0 另有一筆。
    assert len(set(results[0].values())) == 1 + 50


def test_copies_of_a_subsystem_have_independent_noise():
    """兩個相同的子系統：內層的名稱與種子都相同，但完整的名稱不同。"""
    inner = Model(LIBRARY)
    source = inner.add(f"labcontrol.{NOISE}", "雜訊", {"period": 0.01})
    port = inner.add("labcontrol.subsystem.output", "輸出")
    inner.connect((source, "y"), (port, "u"))
    net = Net()
    systems = [net.model.add_subsystem(inner, name) for name in ("甲", "乙")]
    ends = [net.add("math.gain", None, {"gain": 1}, u=(x, port)) for x in systems]
    _, a, b = net.run(*((x, "y") for x in ends), stop=20)
    assert abs(np.corrcoef(a, b)[0, 1]) < 5 / math.sqrt(len(a))


# --- 統計 ---


@pytest.mark.parametrize("seed", [0, 1, 12345678901234567890])
@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_mean_deviation_and_distribution(seed, distribution):
    n = 40_000
    y = noise(n, seed=seed, distribution=distribution, mean=3, std=0.2)
    kurtosis = {"normal": 3, "uniform": 1.8}[distribution]
    assert y.mean() == pytest.approx(3, abs=4 * 0.2 / math.sqrt(n))
    assert y.std() == pytest.approx(0.2, rel=4 * math.sqrt((kurtosis - 1) / (4 * n)))
    exact = {
        "normal": stats.norm(3, 0.2),
        "uniform": stats.uniform(3 - 0.2 * math.sqrt(3), 0.4 * math.sqrt(3)),
    }[distribution]
    assert stats.kstest(y, exact.cdf).pvalue > 1e-4


@pytest.mark.parametrize("period", [0.001, 0.02])
def test_density_is_flat_and_does_not_depend_on_the_period(period):
    """單邊的功率密度在每一段頻率都是 n²；以標準差定義時則是 2 σ² T。"""
    count = 65_536
    for params, exact in (
        ({"noise": "density", "density": 0.3}, 0.09),
        ({"std": 0.3}, 2 * 0.09 * period),
    ):
        y = noise(count, period=period, **params)
        _, density = welch(y, 1 / period, nperseg=256, noverlap=0, window="boxcar")
        bands = density[1:-1].reshape(-1, 127)[0][:120].reshape(8, 15).mean(axis=1)
        assert bands == pytest.approx(np.full(8, exact), rel=5 / math.sqrt(256 * 15))
        lags = np.array([np.mean(y[k:] * y[:-k]) for k in range(1, 6)]) / y.var()
        assert np.abs(lags).max() < 5 / math.sqrt(count)


@pytest.mark.parametrize("period", [0.005, 0.02])
def test_filtered_noise_only_depends_on_the_density(period):
    """一階低通（時間常數 0.2 s）之後的標準差是 n / √(4 τ)，和取樣週期無關；定義成標準差時則會改變。"""
    net = Net()
    density = net.add(NOISE, "密度", {"noise": "density", "density": 0.5, "period": period})
    fixed = net.add(NOISE, "標準差", {"std": 0.5, "period": period})
    lag = {"numerator": [1], "denominator": [0.2, 1]}
    ends = [net.add("continuous.transfer_function", f"低通 {k}", lag, u=(x, "y"))
            for k, x in enumerate((density, fixed))]  # fmt: skip
    _, a, b = net.run(*((x, "y") for x in ends), stop=2000, step=repr(period))
    # 有效的獨立筆數約是 2000 / 0.2 = 10000
    a, b = (x[int(2 / period) :] for x in (a, b))
    assert a.std() == pytest.approx(0.5 / math.sqrt(0.8), rel=0.035)
    # 保持固定的雜訊經過一階低通：變異數是 σ² (1 − d) / (1 + d)，d = e^(−T/τ)
    d = math.exp(-period / 0.2)
    assert b.std() == pytest.approx(0.5 * math.sqrt((1 - d) / (1 + d)), rel=0.035)


# --- 感測器：手算 ---


def test_an_ideal_sensor_returns_the_input_exactly():
    _, true, y = readings({"slope": 0.37, "initial_value": -1.3}, 5)
    assert np.array_equal(true, y)


def test_gain_error_is_counted_from_the_origin():
    block = SensorCharacteristics("甲", {"gain_error": Q(2, "%"), "origin": 100, "bias": 0.5})
    # 100 + 1.02 × 50 + 0.5
    assert output(block, 150.0) == pytest.approx(151.5, abs=1e-12)
    assert output(block, 100.0) == pytest.approx(100.5, abs=1e-12)


def output(block, value, index=0):
    state = block.initialize(InitContext(((),), None))
    return block.outputs(0.0, (np.float64(value),), np.empty(0), state.discrete)[index]


@pytest.mark.parametrize(
    ("value", "exact"),
    [(0.0, 0.0), (0.124, 0.0), (0.125, 0.25), (0.374, 0.25), (-0.126, -0.25), (-0.125, 0.0)],
)
def test_resolution_rounds_to_the_nearest_step(value, exact):
    assert output(SensorCharacteristics("甲", {"resolution": 0.25}), value) == exact


def test_a_ten_bit_converter():
    """0 到 5 V、1024 格：每格 4.8828 mV，最大的讀值是 1023 格。"""
    step = 5 / 1024
    params = {"resolution": step, "limit": "both", "lower": 0, "upper": 1023 * step}
    _, true, y, outside = readings(
        {"slope": 1, "initial_value": -0.5}, 6, outputs=("y", "outside"), **params
    )
    codes = y / step
    assert np.array_equal(codes, np.round(codes))
    assert (codes.min(), codes.max()) == (0, 1023)
    inside = (true >= 0) & (true <= 1023 * step)
    assert np.abs(y - true)[inside].max() <= step / 2 + 1e-12
    assert np.array_equal(outside.astype(bool), ~inside)


@pytest.mark.parametrize(
    ("limit", "exact", "outside"),
    [("both", (-1, 2), (1, 1)), ("lower", (-1, 9), (1, 0)), ("upper", (-9, 2), (0, 1))],
)
def test_range(limit, exact, outside):
    block = SensorCharacteristics("甲", {"limit": limit, "lower": -1, "upper": 2})
    assert [output(block, x) for x in (-9, 9)] == list(exact)
    assert [output(block, x, 1) for x in (-9, 9)] == list(outside)
    assert [output(block, x, 1) for x in (-1, 0.3, 2)] == [0, 0, 0]


def test_readings_stay_on_the_steps_inside_the_range():
    """範圍 −1 到 1.1、每 0.4 一格：讀值只能是 −0.8 到 0.8。"""
    params = {"resolution": 0.4, "limit": "both", "lower": -1, "upper": 1.1}
    block = SensorCharacteristics("甲", params)
    assert [output(block, x) for x in (-5, 1.09, 5)] == pytest.approx([-0.8, 0.8, 0.8])
    # 5 / 0.1 在浮點數中不是剛好 50，最後一格仍須是上限。
    block = SensorCharacteristics("甲", {"resolution": 0.1, "limit": "upper", "upper": 0.3})
    assert output(block, 9) == pytest.approx(0.3, abs=1e-15) and output(block, 9) <= 0.3


def test_the_error_uses_the_order_true_value_noise_range_resolution():
    """1.02 × 1 + 0.1 + 雜訊，再受限並取到最近的一格。"""
    params = {"gain_error": 0.02, "bias": 0.1, "std": 0.03, "seed": 9}
    free = SensorCharacteristics("甲", params)
    value = output(free, 1.0)
    assert value == pytest.approx(1.12 + 0.03 * NoiseSequence("甲", 9)[1], abs=1e-15)
    stepped = SensorCharacteristics("甲", {**params, "resolution": 0.01})
    assert output(stepped, 1.0) == pytest.approx(round(value * 100) / 100, abs=1e-15)
    limited = SensorCharacteristics("甲", {**params, "limit": "upper", "upper": 1.05})
    assert output(limited, 1.0) == 1.05 and output(limited, 1.0, 1)


@pytest.mark.parametrize(("delay", "period", "offset"), [(0.05, 0.01, 0), (0.12, 0.04, 0.02)])
def test_delay(delay, period, offset):
    """讀值是延遲之前的真實值，每次取樣更新一次；開始時是第一筆。"""
    t, _, y = readings(
        {"slope": 2, "initial_value": 7}, 1, delay=delay, period=period, offset=offset
    )
    k = np.floor((t - offset) / period + 1e-9)
    sampled = np.maximum(offset + k * period - delay, offset)
    sampled[k < 0] = 0  # 第一次取樣之前，在時刻 0 計算一次
    assert y == pytest.approx(7 + 2 * sampled, abs=1e-12)


def test_delay_agrees_with_a_chain_of_unit_delays():
    net = Net()
    wave = net.add("sources.sine", "真實", {"frequency": 1.7, "bias": 0})
    block = net.add(SENSOR, "感測器", {"delay": Q(30, "ms"), "period": 0.01}, u=(wave, "y"))
    last = (wave, "y")
    for k in range(3):
        last = (net.add("discrete.unit_delay", f"延遲 {k}", {"period": 0.01}, u=last), "y")
    _, a, b = net.run((block, "y"), last, stop=2, solver="rk45")
    assert np.array_equal(a[3:], b[3:])


def test_noise_of_a_sensor_has_the_requested_size():
    for params, std in (
        ({"std": Q(20, "mV")}, 0.02),
        ({"noise": "density", "density": Q(2, "mV/Hz**0.5"), "period": 0.005}, 0.02),
    ):
        _, true, y = readings({"slope": 0.1}, 100, step=repr(params.get("period", 0.01)), **params)
        error = y - true
        assert error.mean() == pytest.approx(0, abs=5 * std / math.sqrt(len(y)))
        assert error.std() == pytest.approx(std, rel=5 / math.sqrt(2 * len(y)))


def test_averaging_noise_recovers_less_than_one_step():
    """雜訊約半格時，平均可以得到比解析度更細的數值；沒有雜訊時，讀值固定在同一格。"""
    params = {"value": 0.3}
    _, _, quiet = readings(params, 200, kind="sources.constant", resolution=1)
    _, _, noisy = readings(params, 200, kind="sources.constant", resolution=1, std=0.5)
    assert set(quiet) == {0}
    assert noisy.mean() == pytest.approx(0.3, abs=5 * 0.6 / math.sqrt(len(noisy)))


# --- 溫度與單位 ---


def test_celsius_sensor_steps_start_from_the_origin():
    """每 0.5 °C 一格，倍率誤差 1%：40.2 → 40.602 → 40.5 °C。基準是 0 K 時會是 43.65 °C 附近。"""
    params = {
        "gain_error": Q(1, "%"),
        "resolution": Q(0.5, "delta_degC"),
        "origin": Q(0, "degC"),
        "limit": "both",
        "lower": Q(-55, "degC"),
        "upper": Q(125, "degC"),
    }
    assert output(SensorCharacteristics("甲", params), 313.35) - 273.15 == pytest.approx(40.5)
    assert output(SensorCharacteristics("甲", params), 500) - 273.15 == pytest.approx(125)
    wrong = SensorCharacteristics("甲", {**params, "origin": 0})
    assert output(wrong, 313.35) - 273.15 == pytest.approx(43.3335, abs=0.26)


def units(params, source, kind=SENSOR):
    net = Net()
    inputs = {"u": source} if kind == SENSOR else {}
    block = net.add(kind, "甲", params, **inputs)
    found = net.model.check().units
    unit = next((u for ref, u in found.items() if (ref.block_id, ref.port) == (block, "y")), None)
    problems = [w for w in warnings(net) if "單位" in w or "°C" in w]
    return (unit and (unit.text, unit.temperature)), problems


def test_units_follow_the_input_and_mismatches_are_reported():
    volts = ("V", None)
    assert units({"bias": Q(3, "mV"), "resolution": Q(5, "mV")}, Q(1, "V")) == (volts, [])
    density = {"noise": "density", "density": Q(20, "uV/Hz**0.5")}
    assert units(density, Q(1, "V")) == (volts, [])
    celsius = {"bias": Q(0.5, "delta_degC"), "std": Q(0.1, "delta_degC")}
    assert units(celsius, Q(25, "degC")) == (("K", Temperature.ABSOLUTE), [])
    for params in (
        {"bias": Q(1, "A")},
        {"std": Q(1, "A")},
        {"resolution": Q(1, "A")},
        {"noise": "density", "density": Q(1, "V")},
        {"limit": "both", "upper": Q(1, "A")},
        {"gain_error": 0.1, "origin": Q(1, "A")},
    ):
        assert len(units(params, Q(1, "V"))[1]) == 1, params
    # 沒有使用的參數不檢查。
    assert units({"upper": Q(1, "A"), "origin": Q(1, "A")}, Q(1, "V")) == (volts, [])
    # 範圍以 °C 填寫，基準值卻只填 0：會是 0 K。
    mixed = {"limit": "both", "lower": Q(0, "degC"), "upper": Q(50, "degC"), "resolution": 1}
    assert "-273.15" in units(mixed, Q(25, "degC"))[1][0]


def test_units_of_the_noise_source():
    assert units({"std": Q(3, "mV")}, None, NOISE) == (("V", None), [])
    assert units({"mean": Q(20, "degC"), "std": Q(1, "delta_degC")}, None, NOISE)[0] == (
        "K",
        Temperature.ABSOLUTE,
    )
    params = {"noise": "density", "density": Q(1, "mg_0/Hz**0.5")}
    assert units(params, None, NOISE)[0][0].replace(" ", "") in ("m/s**2", "m/s²")
    assert units({"mean": Q(1, "A"), "std": Q(3, "mV")}, None, NOISE)[1]


# --- 錯誤與調整 ---


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"delay": 0.025, "period": 0.01}, ("整數倍", "0.02 s", "0.03 s")),
        ({"delay": 200, "period": 0.01}, ("20,000", "10,000")),
        ({"limit": "both", "lower": 2, "upper": 2}, ("下限", "上限")),
        ({"limit": "both", "lower": 0.1, "upper": 0.9, "resolution": 1}, ("沒有任何一格",)),
        ({"std": -1}, ("標準差",)),
        ({"resolution": -1}, ("解析度",)),
        ({"seed": -1}, ("種子",)),
        ({"offset": 0.1}, ("取樣偏移",)),
    ],
)
def test_wrong_parameters_are_explained(params, words):
    with pytest.raises(LabControlError) as error:
        SensorCharacteristics("甲", params)
    assert all(word in str(error.value) for word in words) and error.value.fix


def test_noise_parameters_are_checked():
    for params in ({"density": -1}, {"period": 0}, {"seed": 0.5}, {"std": math.inf}):
        with pytest.raises(ParameterError):
            Noise("甲", params)


def test_changing_the_range_during_a_run():
    net = Net()
    ramp = net.add("sources.ramp", "真實", {"slope": 1})
    params = {"limit": "upper", "upper": 5, "delay": 0.02, "period": 0.01}
    block = net.add(SENSOR, "感測器", params, u=(ramp, "y"))

    def change(simulation):
        simulation.tune(block, {"upper": 1.5, "bias": 0.25})
        with pytest.raises(LabControlError):
            simulation.tune(block, {"delay": 0.0})

    t, y = net.run((block, "y"), stop=1, then=change)
    after = t > 1.005
    exact = np.minimum(t - 0.02 + 0.25, 1.5)
    assert y[after] == pytest.approx(exact[after], abs=1e-12)


def test_not_a_number_is_reported_instead_of_hidden():
    block = SensorCharacteristics("甲", {"limit": "both", "resolution": 0.1})
    assert math.isnan(output(block, math.nan))


# --- 回授、線性化與存檔 ---


def test_linearization_of_a_delayed_sensor():
    """延遲 2 次、倍率 1.1：特性是 1.1 z⁻²，雜訊與偏移不影響斜率。"""
    net = Net()
    source = net.add("sources.constant", "真實", {"value": 0.4})
    hold = net.add("discrete.zero_order_hold", "取樣", {"period": 0.01}, u=(source, "y"))
    params = {"gain_error": 0.1, "bias": 3, "std": 1, "delay": 0.02, "period": 0.01}
    block = net.add(SENSOR, "感測器", params, u=(hold, "y"))
    model = net.model
    system = linearize(model, (hold, "y"), [(block, "y")], operating_point(model, 0.05)).system
    z = 0.7 + 0.9j
    a, b, c, d = system.a, system.b, system.c, system.d
    value = (c @ np.linalg.solve(z * np.eye(len(a)) - a, b) + d)[0, 0]
    assert value == pytest.approx(1.1 / z**2, rel=1e-6)


def test_sensor_in_a_feedback_loop():
    """積分的受控體沒有直接饋通，因此沒有代數迴路；穩態時讀值等於目標，實際值差一個偏移。"""
    net = Net()
    plant = net.add("continuous.integrator", "水位")
    block = net.add(SENSOR, "感測器", {"bias": 0.2, "delay": 0.05, "period": 0.01}, u=(plant, "y"))
    error = net.add("math.sum", "誤差", {"signs": "+-"}, u1=1.0, u2=(block, "y"))
    net.join(plant, u=(error, "y"))
    _, level, reading = net.run((plant, "y"), (block, "y"), stop=20)
    assert (level[-1], reading[-1]) == pytest.approx((0.8, 1.0), abs=1e-6)


def test_saved_model_gives_the_same_noise():
    net = Net()
    wave = net.add("sources.sine", "真實", {"amplitude": 2})
    params = {"std": 0.1, "seed": 7, "delay": Q(20, "ms"), "limit": "both", "period": 0.01}
    block = net.add(SENSOR, "感測器", params, u=(wave, "y"))
    first = net.run((block, "y"), stop=1)
    net.model = parse_model(dump_model(net.model), LIBRARY).model
    assert np.array_equal(first, net.run((block, "y"), stop=1))
    with Simulation(compile_model(net.model), "0.01") as simulation:
        simulation.run("0.1")


def test_ports_and_states_seen_by_other_tools():
    """沒有設定範圍時只有讀值；設定後，沒有使用「超出範圍」時不提醒。取樣的次數是記號，不是數值。"""
    assert [p.name for p in SensorCharacteristics("甲").output_ports] == ["y"]
    limited = SensorCharacteristics("甲", {"limit": "lower", "delay": 0.2})
    assert [p.name for p in limited.output_ports] == ["y", "outside"]
    assert limited.port_mark("outside") == "超出"
    assert limited.fixed_states(3).tolist() == [True, False, False]
    net = Net()
    block = net.add(SENSOR, "感測器", {"limit": "both"}, u=0.5)
    net.add("output.scope", "紀錄", u1=(block, "y"))
    assert not any("沒有使用" in w or "outside" in w for w in warnings(net))
