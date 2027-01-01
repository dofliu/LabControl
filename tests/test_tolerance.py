"""公差分析：和誤差傳遞的公式、手算與已知的信賴區間比對，以及重現、失敗與中斷。"""

import contextlib
import io
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.integrate
import scipy.stats

from labcontrol.apps.levels import group
from labcontrol.apps.partlibrary import (
    PartError,
    PartValue,
    Tolerance,
    tolerance_ends,
    tolerance_text,
)
from labcontrol.apps.sweep import Measure, Metric, SweepError, Trace, run_sweep
from labcontrol.apps.tolerance import (
    Distribution,
    Method,
    Ratio,
    ToleranceError,
    Toleranced,
    _interval,
    run_corners,
    run_sampling,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Quantity

LIBRARY = load_library()
SCOPE = "labcontrol.output.scope"
ONCE = SimulationSettings(step="1", stop_time="1")
NORMAL = Distribution.NORMAL
PINNED = [0.8771596376353556, -0.14312942736697098, -0.7404724980803252]


def sum_model(values, signs=None):
    """y = ±x1 ± x2 …，每一個都是常數。"""
    model = Model(LIBRARY)
    total = model.add("labcontrol.math.sum", "相加", {"signs": signs or "+" * len(values)})
    scope = model.add(SCOPE, "示波器")
    sources = []
    for i, value in enumerate(values, 1):
        source = model.add("labcontrol.sources.constant", f"來源 {i}", {"value": value})
        model.connect((source, "y"), (total, f"u{i}"))
        sources.append(source)
    model.connect((total, "y"), (scope, "u1"))
    return model, sources, Trace(scope)


def square_model(value):
    """y = x²"""
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "來源", {"value": value})
    product = model.add("labcontrol.math.product", "平方", {"operations": "**"})
    scope = model.add(SCOPE, "示波器")
    for port in model.node(product).block.input_ports:
        model.connect((source, "y"), (product, port.name))
    model.connect((product, "y"), (scope, "u1"))
    return model, source, Trace(scope)


def item(source, size, unit="%", distribution=Distribution.UNIFORM, name="value"):
    minus, plus = size if isinstance(size, tuple) else (size, size)
    return Toleranced((source, name), Tolerance(minus, plus, unit), distribution)


def final(trace, **options):
    return Metric(Measure.FINAL, trace, **options)


# --- 誤差傳遞 ---


@pytest.mark.parametrize("method", [run_sampling, run_corners])
def test_linear_influences_equal_the_error_propagation_formula(method):
    # y = x1 − x2 + x3，公差 ±1、±0.4、±0.3
    model, (a, b, c), trace = sum_model([10.0, 4.0, 3.0], "+-+")
    items = [item(a, 10), item(b, 10, distribution=NORMAL), item(c, 0.3, "1")]
    options = {"count": 40} if method is run_sampling else {}
    found = method(model, ONCE, items, [final(trace)], **options)
    result = found.influences(0)
    truncated = scipy.stats.truncnorm(-3, 3).std() / 3
    expected = [1 / math.sqrt(3), 0.4 * truncated, 0.3 / math.sqrt(3)]
    variance = sum(s**2 for s in expected)
    by_source = {i.item.parameter[0]: i for i in result.items}
    for source, effect, deviation in zip((a, b, c), (2, -0.8, 0.6), expected, strict=True):
        influence = by_source[source]
        assert influence.effect == pytest.approx(effect, rel=1e-9)
        assert influence.deviation == pytest.approx(deviation, rel=1e-9)
        assert influence.share == pytest.approx(deviation**2 / variance, rel=1e-9)
    assert [i.share for i in result.items] == sorted((i.share for i in result.items), reverse=True)
    assert sum(i.share for i in result.items) == pytest.approx(1)
    assert result.fit == pytest.approx(1) and result.notes == ()


def test_sampled_deviation_and_mean_match_the_formula():
    model, (a, b), trace = sum_model([10.0, 4.0])
    found = run_sampling(model, ONCE, [item(a, 10), item(b, 10)], [final(trace)], count=4000)
    summary = found.summary(0)
    sigma = math.sqrt((1 + 0.16) / 3)
    assert abs(summary.mean - 14) < 4 * sigma / math.sqrt(4000)
    assert summary.deviation == pytest.approx(sigma, rel=0.04)  # 標準誤差約 1%
    assert 12.6 <= summary.minimum < 12.8 and 15.2 < summary.maximum <= 15.4
    values = found.column(0)
    assert summary.lowest is found.cases[values.argmin()]
    assert summary.highest is found.cases[values.argmax()]
    assert summary.deviation == pytest.approx(np.std(values, ddof=1))
    assert summary.excluded == 0 and "不是保證" in summary.notes[0]


def test_small_tolerances_match_the_partial_derivatives():
    # y = x1 · x2：∂y/∂x1 = x2，標準差是各自的相對公差
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "電壓", {"value": Quantity(5, "V")})
    gain = model.add("labcontrol.math.gain", "增益", {"gain": 3})
    scope = model.add(SCOPE, "示波器")
    model.connect((source, "y"), (gain, "u"))
    model.connect((gain, "y"), (scope, "u1"))
    items = [item(source, 1), item(gain, 2, name="gain")]
    found = run_sampling(model, ONCE, items, [final(Trace(scope))], count=200)
    top, second = found.influences(0).items
    assert (top.item, second.item) == (items[1], items[0])
    assert top.deviation == pytest.approx(15 * 0.02 / math.sqrt(3), rel=1e-3)
    assert second.deviation == pytest.approx(15 * 0.01 / math.sqrt(3), rel=1e-3)
    assert top.share == pytest.approx(0.8, abs=1e-3)


# --- 分布與重現 ---


def test_distributions():
    uniform = Distribution.UNIFORM.positions("甲", 1, 20000)
    normal = NORMAL.positions("甲", 1, 20000)
    for found in (uniform, normal):
        assert min(found) >= -1 and max(found) <= 1
    assert scipy.stats.kstest(uniform, scipy.stats.uniform(-1, 2).cdf).pvalue > 1e-3
    truncated = scipy.stats.truncnorm(-3, 3, scale=1 / 3)
    assert scipy.stats.kstest(normal, truncated.cdf).pvalue > 1e-3
    assert Distribution.UNIFORM.deviation == pytest.approx(scipy.stats.uniform(-1, 2).std())
    inside = scipy.integrate.quad(lambda z: math.exp(-4.5 * z * z), -1, 1)[0]
    second = scipy.integrate.quad(lambda z: z * z * math.exp(-4.5 * z * z), -1, 1)[0]
    assert NORMAL.deviation == pytest.approx(math.sqrt(second / inside), rel=1e-9)


def test_same_seed_repeats_and_longer_runs_extend():
    model, (a, b), trace = sum_model([10.0, 4.0])
    metrics, one, two = [final(trace)], item(a, 10), item(b, 10)

    def rows(items, **options):
        return [c.values for c in run_sampling(model, ONCE, items, metrics, **options).cases]

    first = rows([one, two], count=20)
    assert rows([one, two], count=20) == first == rows([one, two], count=30)[:20]
    assert rows([one, two], count=20, seed=2) != first
    assert rows([one], count=20) == [(x,) for x, _ in first]  # 增減其他參數時不變
    assert rows([two, one], count=20) == [(y, x) for x, y in first]
    assert abs(np.corrcoef(np.array(rows([one, two], count=2000)).T)[0, 1]) < 0.08


def test_sampled_numbers_never_change():
    # 固定的數值：改變產生的方法會使以前的分析不能重現
    assert Distribution.UNIFORM.positions("公差\nb1\nvalue", 1, 3) == pytest.approx(
        PINNED, rel=1e-12
    )


def test_every_case_equals_a_manual_sweep_and_the_model_is_unchanged():
    model, (a, b), trace = sum_model([Quantity(10, "V"), Quantity(4000, "mV")])
    before, seen = dump_model(model), []
    found = run_sampling(
        model,
        ONCE,
        [item(a, 10), item(b, 0.1, "V")],
        [final(trace)],
        count=5,
        on_case=lambda case, result: seen.append(case),
    )
    assert dump_model(model) == before
    assert seen == [found.nominal, *found.cases] and found.total == 5 and not found.interrupted
    rows = [c.values for c in seen]
    assert all(x.unit == "V" and y.unit == "mV" for x, y in rows)
    manual = run_sweep(model, ONCE, [(a, "value"), (b, "value")], rows, [final(trace)])
    assert [c.readings[0].value for c in manual.cases[1:]] == list(found.column(0))
    for (x, y), value in zip(rows[1:], found.column(0), strict=True):
        assert 9 <= x.value <= 11 and 3900 <= y.value <= 4100
        assert value == pytest.approx(x.value + y.value / 1000, rel=1e-12)
    assert found.nominal.readings[0].value == 14


# --- 上下限的組合 ---


def test_corners_list_every_combination():
    model, (a, b), trace = sum_model([Quantity(10, "V"), Quantity(4, "V")])
    items = [item(a, (1, 2), "V"), item(b, 25)]
    found = run_corners(model, ONCE, items, [final(trace, maximum=15)])
    assert found.method is Method.CORNERS and found.total == 4
    pairs = [tuple(q.value for q in c.values) for c in found.cases]
    assert pairs == [(9, 3), (9, 5), (12, 3), (12, 5)]
    assert found.positions[0] == pytest.approx((-1 / 3, 0))
    summary = found.summary(0)
    assert (summary.minimum, summary.maximum) == (12, 17)
    assert summary.mean is None and summary.deviation is None
    assert len(summary.notes) == 1 and "不保證包含最差" in summary.notes[0]
    assert found.ratio() == Ratio(3, 4, None, None)
    assert [i.effect for i in found.influences(0).items] == pytest.approx([3, 2])


def test_corners_can_miss_the_worst_case_in_the_middle():
    model, source, trace = square_model(0.0)
    parts = [item(source, 1, "1")]
    corners = run_corners(model, ONCE, parts, [final(trace, minimum=0.5)])
    assert corners.summary(0).minimum == corners.summary(0).maximum == 1
    assert corners.ratio().value == 1  # 組合全部合格，實際上約有 71% 不合格
    assert "範圍之外" in corners.summary(0).notes[1]
    assert corners.influences(0).fit < 0.1 and "只供參考" in corners.influences(0).notes[0]
    sampled = run_sampling(model, ONCE, parts, [final(trace, minimum=0.5)], count=500)
    assert sampled.summary(0).minimum < 0.01
    ratio = sampled.ratio()
    assert ratio.low < 1 - math.sqrt(0.5) < ratio.high


def test_one_parameter_corners_are_ranked():
    model, (a,), trace = sum_model([10.0])
    (only,) = run_corners(model, ONCE, [item(a, 10)], [final(trace)]).influences(0).items
    assert only.share == 1 and only.effect == pytest.approx(2)


# --- 合格的比例 ---


@pytest.mark.parametrize(
    ("passed", "total", "low", "high"),
    [(0, 10, 0, 0.3085), (10, 10, 0.6915, 1), (5, 10, 0.1871, 0.8129), (1, 1, 0.025, 1)],
)
def test_interval_matches_published_values(passed, total, low, high):
    assert _interval(passed, total) == pytest.approx((low, high), abs=5e-5)


@pytest.mark.parametrize(("passed", "total"), [(0, 7), (3, 20), (985, 1000), (30, 30)])
def test_interval_agrees_with_scipy(passed, total):
    expected = scipy.stats.binomtest(passed, total).proportion_ci(0.95, "exact")
    assert _interval(passed, total) == pytest.approx((expected.low, expected.high), rel=1e-9)


def test_ratio_covers_the_true_value():
    # x 均勻分布在 9 到 11，上限 10.5 的機率是 0.75；下限 9.2 是 0.9；兩者同時是 0.65
    model, (a,), trace = sum_model([10.0])
    metrics = [final(trace, maximum=10.5), final(trace, minimum=9.2), final(trace)]
    found = run_sampling(model, ONCE, [item(a, 10)], metrics, count=1000)
    for metric, truth in ((0, 0.75), (1, 0.9), (None, 0.65)):
        ratio = found.ratio(metric)
        assert ratio.total == 1000 and ratio.low < ratio.value < ratio.high
        assert ratio.low < truth < ratio.high and ratio.high - ratio.low < 0.07
    with pytest.raises(ToleranceError, match="沒有限制條件"):
        found.ratio(2)


# --- 失敗與中斷 ---


def servo_like(nominal=1.0):
    """飽和的下限有公差，上限固定是 1：下限超過 1 的各次不能建立。"""
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "來源", {"value": -5})
    limiter = model.add("labcontrol.nonlinear.saturation", "飽和", {"lower": nominal, "upper": 1.0})
    scope = model.add(SCOPE, "示波器")
    model.connect((source, "y"), (limiter, "u"))
    model.connect((limiter, "y"), (scope, "u1"))
    return model, limiter, Trace(scope)


def test_failed_cases_count_as_not_passing_and_are_excluded():
    model, limiter, trace = servo_like(0.9)
    parts = [item(limiter, 0.2, "1", name="lower")]
    found = run_sampling(model, ONCE, parts, [final(trace, maximum=5)], count=200)
    failed = sum(c.error is not None for c in found.cases)
    assert 20 < failed < 80  # 機率是 1/4
    summary, ratio = found.summary(0), found.ratio()
    assert summary.excluded == failed and summary.maximum <= 1
    assert ratio.passed == 200 - failed and ratio.total == 200
    influences = found.influences(0)
    assert influences.items[0].effect == pytest.approx(0.4, rel=1e-9)
    assert f"{failed} 次不能求得" in influences.notes[0]


def test_results_that_cannot_be_ranked_say_why():
    model, (a, b), trace = sum_model([10.0, 4.0])
    other = model.add("labcontrol.sources.constant", "無關", {"value": 1.0})
    unused = model.add("labcontrol.output.terminator", "終端")
    port = model.node(unused).block.input_ports[0].name
    model.connect((other, "y"), (unused, port))
    few = run_sampling(model, ONCE, [item(a, 1), item(b, 1)], [final(trace)], count=3)
    with pytest.raises(ToleranceError, match="只有 4 次可以求得，至少要 5 次"):
        few.influences(0)
    flat = run_sampling(model, ONCE, [item(other, 1)], [final(trace)], count=10)
    with pytest.raises(ToleranceError, match="沒有隨參數改變"):
        flat.influences(0)
    # 每一次都不能求得：沒有穩定的步階可以分析
    settle = Metric(Measure.SETTLING_TIME, trace, start=0, maximum=1)
    none = run_sampling(model, ONCE, [item(a, 1)], [settle], count=5)
    if not np.isfinite(none.column(0)).any():
        with pytest.raises(ToleranceError, match="沒有任何一次"):
            none.summary(0)


def test_cancelled_runs_keep_finished_cases():
    model, (a,), trace = sum_model([10.0])
    done = []
    options = {"on_case": lambda c, r: done.append(c)}
    full = run_sampling(model, ONCE, [item(a, 10)], [final(trace, maximum=10)], count=20)
    part = run_sampling(
        model,
        ONCE,
        [item(a, 10)],
        [final(trace, maximum=10)],
        count=20,
        cancelled=lambda: len(done) == 6,
        **options,
    )
    assert part.interrupted and len(part.cases) == 5 and len(part.positions) == 6
    assert list(part.column(0)) == list(full.column(0))[:5]
    assert part.ratio().total == 5 and part.influences(0).items[0].share == 1
    none = run_corners(model, ONCE, [item(a, 1)], [final(trace, maximum=1)], cancelled=lambda: True)
    assert none.nominal is None and none.cases == () and none.positions == ()
    with pytest.raises(ToleranceError, match="還沒有完成"):
        none.ratio()
    with pytest.raises(ToleranceError, match="沒有任何一次"):
        none.summary(0)
    with pytest.raises(ToleranceError, match="只有 0 次"):
        none.influences(0)


def test_one_sample_has_no_deviation(recwarn):
    model, (a,), trace = sum_model([10.0])
    summary = run_sampling(model, ONCE, [item(a, 10)], [final(trace)], count=1).summary(0)
    assert summary.deviation is None and summary.mean == summary.minimum == summary.maximum
    assert not recwarn.list


def test_fit_is_adjusted_for_the_number_of_parameters():
    model, source, trace = square_model(1.0)
    found = run_corners(model, ONCE, [item(source, 1, "1")], [final(trace)])
    # x = 0、1、2，y = 0、1、4：R² = 12/13，調整後是 1 − (1/13) × 2/1
    assert found.influences(0).fit == pytest.approx(11 / 13)


def test_combinations_on_one_side_cannot_be_ranked():
    # 第一個參數在下限與標稱值時都不能求得：只剩同一側的 16 組，不能分辨它的影響
    model, sources, trace = sum_model([10.0] * 5)
    found = run_corners(model, ONCE, [item(s, 10) for s in sources], [final(trace)])

    def broken(case):
        return replace(case, readings=(replace(case.readings[0], value=math.nan),))

    cases = tuple(broken(c) if c.values[0] < 10 else c for c in found.cases)
    with pytest.raises(ToleranceError, match="不足以分辨"):
        replace(found, cases=cases, nominal=broken(found.nominal)).influences(0)


# --- 公差的寫法 ---


def test_both_ends_are_checked_and_the_block_is_named():
    model, limiter, trace = servo_like(0.5)
    duty = model.add("labcontrol.motors.dc_motor", "馬達", {"resistance": Quantity(1, "ohm")})
    with pytest.raises(ToleranceError, match="超出範圍") as caught:
        run_corners(model, ONCE, [item(duty, 150, name="resistance")], [final(trace)])
    assert caught.value.block == "馬達"
    spec = ParamSpec("ratio", "比例", 0.5, minimum=0, maximum=1)
    assert tolerance_ends(spec, 0.5, Tolerance(0.5, 0.5, "1")) == (0, 1)
    with pytest.raises(PartError, match="超出範圍"):
        tolerance_ends(spec, 0.5, Tolerance(0.1, 0.6, "1"))


def test_single_value_of_an_array_parameter_shows_its_tolerance():
    spec = ParamSpec("gain", "增益", 1.0, ParamKind.ARRAY, ndim=(0, 1))
    assert tolerance_text(spec, PartValue(2.0, tolerance=Tolerance(5, 5))) == "±5%"
    assert tolerance_text(spec, PartValue([1.0, 2.0])) == ""


def test_temperature_uses_a_difference():
    model, (a,), trace = sum_model([Quantity(25, "degC")])
    found = run_corners(model, ONCE, [item(a, (2, 3), "K")], [final(trace, unit="degC")])
    assert list(found.column(0)) == pytest.approx([23, 28])
    with pytest.raises(ToleranceError, match="溫度沒有比例"):
        run_corners(model, ONCE, [item(a, 1)], [final(trace)])


def test_default_values_use_the_unit_of_the_parameter():
    model = Model(LIBRARY)
    motor = model.add("labcontrol.motors.dc_motor", "馬達")
    supply = model.add("labcontrol.sources.constant", "電源", {"value": Quantity(12, "V")})
    scope = model.add(SCOPE, "示波器")
    model.connect((supply, "y"), (motor, "v"))
    load = model.add("labcontrol.sources.constant", "負載", {"value": Quantity(0, "N*m")})
    model.connect((load, "y"), (motor, "t1"))
    model.connect((motor, "w"), (scope, "u1"))
    short = SimulationSettings(step="0.0001", stop_time="0.001")
    nominal = model.node(motor).block.params["resistance"]
    parts = [item(motor, 10, name="resistance")]
    found = run_corners(model, short, parts, [final(Trace(scope))])
    values = [c.values[0] for c in found.cases]
    assert [v.value for v in values] == pytest.approx([0.9 * nominal, 1.1 * nominal])
    assert values[0].unit == "ohm" and "電樞電阻" in found.cases[0].text


def test_parameter_inside_a_subsystem():
    model, (a, b), trace = sum_model([10.0, 4.0])
    model.place({node.id: (100 * i, 0) for i, node in enumerate(model.nodes)})
    outer = group(model, [a])
    path = next(p for p, name, _ in model.walk() if name.endswith("來源 1"))
    assert path.startswith(f"{outer}/")
    found = run_corners(model, ONCE, [item(path, 10)], [final(trace)])
    assert list(found.column(0)) == [13, 15]
    assert found.names[0].endswith("來源 1」的數值")


def refused(match, items=None, error=LabControlError, run=run_sampling, **options):
    model, (a, b), trace = sum_model([10.0, 0.0])
    parts = [item(a, 10)] if items is None else items(a, b)
    metrics = options.pop("metrics", [final(trace)])
    with pytest.raises(error, match=f"(?s){match}"):
        run(model, ONCE, parts, metrics, on_case=lambda *_: pytest.fail("不應開始模擬"), **options)


def test_wrong_settings_are_refused_before_simulating():
    refused("來源 2.*沒有使數值改變.*0 時不能用 %", lambda a, b: [item(b, 10)])
    refused("沒有使數值改變", lambda a, b: [item(a, 0)], ToleranceError)
    refused("負數", lambda a, b: [item(a, -1)], ToleranceError)
    refused("單位有誤", lambda a, b: [item(a, 1, "V")], ToleranceError)
    refused("至少指定一個參數", lambda a, b: [], SweepError)
    refused("至少指定一個參數", lambda a, b: [], SweepError, run_corners)
    refused("指定了兩次", lambda a, b: [item(a, 1), item(a, 2)], SweepError)
    refused("沒有參數「gain」", lambda a, b: [item(a, 1, name="gain")], SweepError)
    refused("沒有指定指標", metrics=[])
    for count in (0, -1, 2.5, True):
        refused("抽樣的次數", count=count)
    refused("抽樣的種子", seed=-1)
    refused("超過上限", count=10**9)
    refused("超過上限", lambda a, b: [item(a, 1)] * 40, SweepError, run_corners)


def test_vectors_and_integers_have_no_tolerance():
    model, (a,), trace = sum_model([[1.0, 2.0]])
    with pytest.raises(ToleranceError, match="單一的數值"):
        run_corners(model, ONCE, [item(a, 1)], [final(trace)])
    with pytest.raises(ToleranceError, match="單一的數值"):
        run_corners(model, ONCE, [item(trace.record, 1, name="every")], [final(trace)])


def test_percent_depends_on_the_entered_unit():
    """常數可以是任何量：電壓可以用 %，溫度不行，溫差可以。"""
    for value, ends in (
        (Quantity(12, "V"), (11.88, 12.12)),
        (Quantity(-5, "V"), (-5.05, -4.95)),
        (Quantity(10, "delta_degC"), (9.9, 10.1)),
        (3, (2.97, 3.03)),
    ):
        model, (a,), trace = sum_model([value])
        found = run_corners(model, ONCE, [item(a, 1)], [final(trace)])
        assert list(found.column(0)) == pytest.approx(ends)
    model, (a,), trace = sum_model([Quantity(300, "K")])
    with pytest.raises(ToleranceError, match="溫度沒有比例"):
        run_corners(model, ONCE, [item(a, 1)], [final(trace)])


# --- 使用說明 ---


def test_user_guide_example():
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 公差分析\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert printed.getvalue() == section.split("```text\n")[1].split("```")[0]
