"""公差分析：參數在公差內改變時，指標的範圍、合格的比例與影響最大的參數。

只負責產生各次的參數與整理結果，模擬由 ``run_sweep`` 執行。不依賴 Qt。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any

import numpy as np

from labcontrol.apps.partlibrary import Tolerance, tolerance_ends
from labcontrol.apps.sweep import (
    Case,
    Metric,
    Parameter,
    check_count,
    parameter_specs,
    run_sweep,
)
from labcontrol.blocks.noise import NoiseSequence
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.units import Quantity
from labcontrol.engine.recording import Result

CONFIDENCE = 0.95
GOOD_FIT = 0.9
_SIGMAS = 3.0  # 常態分布時，公差的上下限是幾倍標準差


class ToleranceError(LabControlError):
    """公差的設定不合規定，或結果不足以求得統計。"""


class Distribution(Enum):
    """抽樣時數值在公差內的分布。值是代號，``label`` 是顯示的名稱。"""

    UNIFORM = "uniform"
    NORMAL = "normal"

    @property
    def label(self) -> str:
        return {"uniform": "均勻分布", "normal": "常態分布"}[self.value]

    @property
    def deviation(self) -> float:
        """標準差和公差範圍一半的比。"""
        if self is Distribution.UNIFORM:
            return 1 / math.sqrt(3)
        # 截掉 3 倍標準差以外的部分後，標準差略小於 1/3。
        density = math.exp(-(_SIGMAS**2) / 2) / math.sqrt(2 * math.pi)
        return math.sqrt(1 - 2 * _SIGMAS * density / math.erf(_SIGMAS / math.sqrt(2))) / _SIGMAS

    def positions(self, name: str, seed: int, count: int) -> list[float]:
        """``count`` 個在 −1（下限）到 1（上限）之間的位置，只由名稱、種子與次序決定。"""
        uniform = NoiseSequence(name, seed, uniform=True)
        found = [uniform[k] / math.sqrt(3) for k in range(count)]
        if self is Distribution.UNIFORM:
            return found
        from scipy.special import ndtri

        inside = math.erf(_SIGMAS / math.sqrt(2))  # 落在公差內的機率
        return [float(ndtri(0.5 + 0.5 * inside * z)) / _SIGMAS for z in found]


@dataclass(frozen=True)
class Toleranced:
    """一個有公差的參數；標稱值是模型中的值。"""

    parameter: Parameter
    tolerance: Tolerance
    distribution: Distribution = Distribution.UNIFORM


class Method(Enum):
    """產生各次參數的方法。"""

    SAMPLING = "sampling"
    CORNERS = "corners"


@dataclass(frozen=True)
class Summary:
    """一個指標的範圍。

    ``lowest`` 與 ``highest`` 是得到最小與最大值的那一次。``mean`` 與 ``deviation``（標準差）只有
    抽樣時才有，上下限的組合不代表實際的分布。``excluded`` 是沒有計入的次數：模擬失敗、不能求得，
    或無限大（例如沒有安定）。
    """

    minimum: float
    maximum: float
    lowest: Case
    highest: Case
    mean: float | None
    deviation: float | None
    excluded: int
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Ratio:
    """符合限制條件的次數。

    ``low`` 與 ``high`` 是合格比例的 95% 信賴區間，只包含抽樣的誤差，不包含模型與公差本身的
    誤差。上下限的組合不是抽樣，兩者是 None，比例也不能當成良率。
    """

    passed: int
    total: int
    low: float | None
    high: float | None

    @property
    def value(self) -> float:
        return self.passed / self.total


@dataclass(frozen=True)
class Influence:
    """一個參數對指標的影響。``name`` 是模組與參數的名稱。

    ``effect`` 是參數由下限變到上限時指標的改變量，``deviation`` 是這個參數單獨造成的標準差，
    ``share`` 是占變異數的比例，合計是 1。
    """

    item: Toleranced
    name: str
    effect: float
    deviation: float
    share: float


@dataclass(frozen=True)
class Influences:
    """由大到小排列的影響。``fit`` 是直線關係能解釋的比例（調整後的 R²），越接近 1 越可信。"""

    items: tuple[Influence, ...]
    fit: float
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ToleranceResult:
    """已經完成的各次模擬。

    ``nominal`` 是全部參數都是標稱值的那一次，不列入 ``cases`` 與統計。``positions`` 是每一次
    各參數在公差內的位置，−1 是下限，1 是上限，第一列是標稱值。``names`` 是各參數的名稱。
    """

    items: tuple[Toleranced, ...]
    names: tuple[str, ...]
    metrics: tuple[Metric, ...]
    method: Method
    nominal: Case | None
    cases: tuple[Case, ...]
    positions: tuple[tuple[float, ...], ...]
    total: int

    @property
    def interrupted(self) -> bool:
        return len(self.cases) < self.total

    def column(self, metric: int) -> np.ndarray:
        """第 ``metric`` 個指標（由 0 起算）在各次模擬的數值。"""
        return np.array([case.readings[metric].value for case in self.cases], dtype=np.float64)

    def summary(self, metric: int) -> Summary:
        values = self.column(metric)
        usable = np.flatnonzero(np.isfinite(values))
        if not len(usable):
            raise self._error(metric, "沒有任何一次可以求得", "查看各次模擬失敗的原因")
        kept = values[usable]
        low, high = int(usable[kept.argmin()]), int(usable[kept.argmax()])
        sampled = self.method is Method.SAMPLING
        if sampled:
            notes = ["抽樣的最小與最大值會隨次數增加而擴大，不是保證的上下限"]
        else:
            notes = ["上下限的組合不保證包含最差的情況，最差的可能在公差的中間"]
            if self.nominal is not None:
                middle = self.nominal.readings[metric].value
                if middle < values[low] or middle > values[high]:
                    notes.append("標稱值的結果已經在這個範圍之外，請改用抽樣")
        return Summary(
            float(values[low]),
            float(values[high]),
            self.cases[low],
            self.cases[high],
            float(kept.mean()) if sampled else None,
            float(kept.std(ddof=1)) if sampled and len(kept) > 1 else None,
            len(values) - len(kept),
            tuple(notes),
        )

    def ratio(self, metric: int | None = None) -> Ratio:
        """符合第 ``metric`` 個指標的限制的比例；省略時須同時符合全部的限制。

        失敗或不能求得的視為不符合。
        """
        chosen = range(len(self.metrics)) if metric is None else [metric]
        limited = [i for i in chosen if self.metrics[i].limited]
        if not limited:
            raise self._error(metric, "沒有限制條件", "在指標填入 minimum 或 maximum")
        total = len(self.cases)
        if not total:
            raise self._error(metric, "還沒有完成任何一次模擬", "重新執行")
        passed = sum(all(case.readings[i].passed for i in limited) for case in self.cases)
        if self.method is Method.CORNERS:
            return Ratio(passed, total, None, None)
        return Ratio(passed, total, *_interval(passed, total))

    def influences(self, metric: int) -> Influences:
        """以直線關係估計每個參數的影響，使用全部可以求得的結果，包含標稱值。

        指標和參數是直線關係時，標準差和誤差傳遞的公式相同。假設各參數互不相關。
        """
        finished = self.cases if self.nominal is None else (self.nominal, *self.cases)
        values = np.array([case.readings[metric].value for case in finished], dtype=np.float64)
        usable = np.isfinite(values)
        y, count = values[usable], len(self.items)
        needed = 2 * count + 1
        if len(y) < needed:
            raise self._error(
                metric, f"只有 {len(y)} 次可以求得，至少要 {needed} 次", "增加抽樣的次數"
            )
        spread = float(np.abs(y - y.mean()).max())
        if spread <= 1e-12 * float(np.abs(y).max()):
            raise self._error(metric, "沒有隨參數改變，不能比較影響", "確認參數和這個訊號有關")
        design = np.column_stack([np.ones(len(y)), np.array(self.positions)[usable]])
        found, _, rank, _ = np.linalg.lstsq(design, y)
        if rank <= count:
            raise self._error(metric, "可以求得的組合不足以分辨各個參數", "改用抽樣，或縮小公差")
        rest = float(np.sum((y - design @ found) ** 2))
        whole = float(np.sum((y - y.mean()) ** 2))
        fit = max(0.0, 1 - rest / whole * (len(y) - 1) / (len(y) - count - 1))
        slopes = found[1:]
        deviations = [
            abs(float(b)) * item.distribution.deviation
            for b, item in zip(slopes, self.items, strict=True)
        ]
        total = sum(d**2 for d in deviations)
        items = [
            Influence(item, name, 2 * float(b), d, d**2 / total if total else 0.0)
            for item, name, b, d in zip(self.items, self.names, slopes, deviations, strict=True)
        ]
        notes = []
        if fit < GOOD_FIT:
            notes.append(
                f"直線關係只能解釋 {100 * fit:.0f}% 的變化，排序只供參考；"
                "參數之間可能互相影響，或最大值在公差的中間"
            )
        if len(y) < len(values):
            notes.append(f"有 {len(values) - len(y)} 次不能求得，沒有計入")
        return Influences(tuple(sorted(items, key=lambda i: -i.share)), float(fit), tuple(notes))

    def _error(self, metric: int | None, reason: str, fix: str) -> ToleranceError:
        name = "" if metric is None else f"指標「{self.metrics[metric].measure.label}」"
        return ToleranceError(f"{name}{reason}", fix=fix)


def run_sampling(
    model: Model,
    settings: SimulationSettings,
    items: Sequence[Toleranced],
    metrics: Sequence[Metric],
    *,
    count: int = 1000,
    seed: int = 1,
    cancelled: Callable[[], bool] | None = None,
    on_case: Callable[[Case, Result | None], None] | None = None,
) -> ToleranceResult:
    """在公差內獨立抽樣 ``count`` 次，另外模擬一次標稱值；``model`` 不變。

    種子相同時結果相同。每個參數的數列只由種子與它自己決定，因此增加次數時，前面的各次不變；
    增減其他參數時，它的數值也不變。``cancelled`` 與 ``on_case`` 和 ``run_sweep`` 相同，
    ``on_case`` 的第一次是標稱值。
    """
    for name, value, least in (("次數", count, 1), ("種子", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ToleranceError(f"抽樣的{name}「{value}」不合規定", fix=f"填入 {least} 以上的整數")
    check_count(count + 1)
    columns = [
        item.distribution.positions("\n".join(("公差", *item.parameter)), seed, count)
        for item in items
    ]
    rows = list(zip(*columns, strict=True))
    return _run(Method.SAMPLING, model, settings, items, rows, metrics, cancelled, on_case)


def run_corners(
    model: Model,
    settings: SimulationSettings,
    items: Sequence[Toleranced],
    metrics: Sequence[Metric],
    *,
    cancelled: Callable[[], bool] | None = None,
    on_case: Callable[[Case, Result | None], None] | None = None,
) -> ToleranceResult:
    """模擬全部參數的上下限組合（n 個參數是 2ⁿ 次），另外模擬一次標稱值；``model`` 不變。

    **不保證包含最差的情況**：指標隨參數先增後減時（例如共振），最差的在公差的中間。
    """
    check_count(2 ** len(items) + 1)
    rows = list(product((-1.0, 1.0), repeat=len(items)))
    return _run(Method.CORNERS, model, settings, items, rows, metrics, cancelled, on_case)


@dataclass(frozen=True)
class _Span:
    """一個參數的標稱值、下限與上限，以使用者填寫的單位表示。"""

    nominal: float
    low: float
    high: float
    unit: str | None
    name: str

    @property
    def middle(self) -> float:
        """標稱值在公差內的位置；兩側的公差不同時不是 0。"""
        return 2 * (self.nominal - self.low) / (self.high - self.low) - 1

    def at(self, position: float) -> Any:
        if position in (-1, 1):
            value = self.low if position < 0 else self.high
        else:
            value = self.low + (self.high - self.low) * (position + 1) / 2
            value = min(max(value, self.low), self.high)
        return self.entered(value)

    def entered(self, value: float) -> Any:
        return value if self.unit is None else Quantity(value, self.unit)


def _run(
    method: Method,
    model: Model,
    settings: SimulationSettings,
    items: Sequence[Toleranced],
    positions: list[tuple[float, ...]],
    metrics: Sequence[Metric],
    cancelled: Callable[[], bool] | None,
    on_case: Callable[[Case, Result | None], None] | None,
) -> ToleranceResult:
    items = tuple(items)
    spans = _spans(model, items)  # 先取得名稱，執行中修改模型也不受影響
    rows = [tuple(span.entered(span.nominal) for span in spans)]
    rows += [tuple(s.at(z) for s, z in zip(spans, row, strict=True)) for row in positions]
    found = run_sweep(
        model,
        settings,
        [item.parameter for item in items],
        rows,
        metrics,
        cancelled=cancelled,
        on_case=on_case,
    )
    places = [tuple(span.middle for span in spans), *positions][: len(found.cases)]
    return ToleranceResult(
        items,
        tuple(span.name for span in spans),
        found.metrics,
        method,
        found.cases[0] if found.cases else None,
        found.cases[1:],
        tuple(places),
        len(positions),
    )


def _spans(model: Model, items: Sequence[Toleranced]) -> list[_Span]:
    """由模型中的值與公差求得上下限；沒有寫單位的值使用參數的單位。"""
    specs = parameter_specs(model, [item.parameter for item in items])
    names = {path: name for path, name, _ in model.walk()}
    spans = []
    for item, spec in zip(items, specs, strict=True):
        path, name = item.parameter
        node = model.find(path)
        value = node.params.get(name, spec.default)
        if not isinstance(value, Quantity) and spec.unit not in (None, "1"):
            value = Quantity(value, spec.unit)
        try:
            ends = tolerance_ends(spec, value, item.tolerance)
        except LabControlError as error:
            raise ToleranceError(error.reason, fix=error.fix, block=node.name) from error
        unit = value.unit if isinstance(value, Quantity) else None
        nominal, low, high = (
            float(x.value if isinstance(x, Quantity) else x) for x in (value, *ends)
        )
        if not low < high:
            raise ToleranceError(
                f"參數「{spec.label}」的公差沒有使數值改變",
                fix="填入大於 0 的公差；標稱值是 0 時不能用 %，改用和數值同類的單位",
                block=node.name,
            )
        spans.append(_Span(nominal, low, high, unit, f"「{names[path]}」的{spec.label}"))
    return spans


def _interval(passed: int, total: int) -> tuple[float, float]:
    """比例的信賴區間（Clopper–Pearson）；全部合格時，下限仍然小於 1。"""
    from scipy.stats import beta

    tail = (1 - CONFIDENCE) / 2
    low = 0.0 if passed == 0 else float(beta.ppf(tail, passed, total - passed + 1))
    high = 1.0 if passed == total else float(beta.ppf(1 - tail, passed + 1, total - passed))
    return low, high
