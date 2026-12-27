"""運算工作台的線性代數：聯立方程式、最小平方、特徵值與矩陣分解。"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from labcontrol.analysis.linear import (
    Decomposition,
    Solution,
    cholesky,
    eigen,
    least_squares,
    lu,
    qr,
    solve,
    svd,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    MOST_MARKS,
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    labelled,
    named,
    number,
)

_MOST_ROWS = 200  # 表格只用來確認結果；全部的結果在變數中
_MOST_COLUMNS = 12
_MOST_TRACES = 4
_WIDE = 1e3  # 奇異值相差這麼多倍時，圖的縱軸使用對數


class Kind(enum.Enum):
    SOLVE = "聯立方程式 A x = b"
    LEAST_SQUARES = "最小平方 A x ≈ b"
    EIGEN = "特徵值與特徵向量"
    LU = "LU 分解"
    QR = "QR 分解"
    CHOLESKY = "Cholesky 分解"
    SVD = "奇異值分解（SVD）"


EQUATIONS = (Kind.SOLVE, Kind.LEAST_SQUARES)
# 各種分解的函式、因子的名稱，以及它們和 A 的關係。
_FACTORS: dict[Kind, tuple[Callable[[Variable], Decomposition], tuple[str, ...], str]] = {
    Kind.LU: (lu, ("P", "L", "U"), "A = P L U"),
    Kind.QR: (qr, ("Q", "R"), "A = Q R"),
    Kind.CHOLESKY: (cholesky, ("L",), "A = L Lᴴ"),
    Kind.SVD: (svd, ("U", "S", "V"), "A = U diag(S) Vᴴ"),
}


@dataclass(frozen=True, eq=False)
class LinearSettings:
    """``b`` 是方程式的右側；``minimum_norm`` 表示最小平方的資料不足時，取長度最小的解。"""

    kind: Kind = Kind.SOLVE
    b: Variable | None = None
    minimum_norm: bool = False


def usable_matrix(variable: Variable) -> bool:
    """能否當成 A：矩陣，或每個時刻一個向量的時間序列（只用於最小平方）。"""
    dimensions = 2 if variable.time is None else 1
    return _numeric(variable) and len(variable.shape) == dimensions


def usable_right_side(variable: Variable) -> bool:
    return _numeric(variable) and variable.values.ndim > 0


def _numeric(variable: Variable) -> bool:
    return variable.values.dtype in (np.float64, np.complex128) and variable.values.size > 0


def matches(a: Variable, b: Variable | None) -> bool:
    """b 的大小與時刻能否當成 A 的右側；用來自動選擇，不合時由計算說明原因。"""
    if b is None or b is a:
        return False
    if a.time is not None:
        return b.time is not None and len(b.shape) < 2 and np.array_equal(a.time, b.time)
    count = len(a.values)
    return b.shape == (count,) if b.time is not None else len(b.values) == count


def suggested_kind(a: Variable, has_right_side: bool) -> Kind:
    """開啟時選擇的計算：依 A 的形狀，以及有沒有可以當成 b 的變數。"""
    if a.time is not None or a.shape[0] != a.shape[1]:
        return Kind.LEAST_SQUARES if has_right_side else Kind.SVD
    return Kind.SOLVE if has_right_side else Kind.EIGEN


def analyse(variable: Variable, settings: LinearSettings) -> Outcome:
    if settings.kind in EQUATIONS:
        return _equations(variable, settings)
    if settings.kind is Kind.EIGEN:
        return _eigen(variable)
    return _decomposition(variable, settings.kind)


# --- 方程式 ---


def _right_side(settings: LinearSettings) -> Variable:
    if settings.b is None:
        raise SettingsError(
            "沒有可以當成 b 的變數", fix="先以「輸入數值」或「匯入資料」加入方程式右側的數值"
        )
    return settings.b


def _solution_name(a: Variable, b: Variable) -> str:
    """結果的名稱；不可和 A 相同，否則重複執行程式時 A 已經改變。"""
    name = f"{b.name}_解"
    return f"{a.name}_{name}" if a.name in (name, f"{name}_殘差") else name


def _equations(a: Variable, settings: LinearSettings) -> Outcome:
    b, name = _right_side(settings), _solution_name(a, _right_side(settings))
    if settings.kind is Kind.SOLVE:
        done = solve(a, b, name)
    else:
        done = least_squares(a, b, name, minimum_norm=settings.minimum_norm)
    note = f"由「{a.name}」（A）與「{b.name}」（b）計算，{settings.kind.value}"
    if settings.minimum_norm and settings.kind is Kind.LEAST_SQUARES:
        note += "，資料不足時取長度最小的解"
    x, residual = done.x, done.residual
    if x.time is None:
        titles = ("未知數", *_columns(x, "第 {} 欄", x.name))
        places = np.arange(1.0, len(x.values) + 1)
    else:
        titles, places = ("時間 (s)", *_columns(x, "未知數 {}", x.name)), x.time
    return Outcome(
        (named(x, x.name, note), named(residual, residual.name, note)),
        _solution_charts(b, done, settings.kind),
        titles,
        tuple(
            (number(place), *cells) for place, cells in zip(places, _cells(x.values), strict=False)
        ),
        (_reliability(done), *done.notes, *_omitted(x), *_not_drawn(x, residual)),
    )


def _reliability(done: Solution) -> str:
    size = float(np.sqrt(np.mean(np.abs(done.residual.values) ** 2)))
    unit = "" if done.residual.unit in (None, "1") else f" {done.residual.unit}"
    return (
        f"條件數 {_size(done.condition)}（調整大小後 {_size(done.scaled_condition)}），"
        f"秩 {done.rank}，殘差的 RMS {size:.3g}{unit}"
    )


def _solution_charts(b: Variable, done: Solution, kind: Kind) -> tuple[Chart, ...]:
    x, residual = done.x, done.residual
    if np.iscomplexobj(x.values) or np.iscomplexobj(residual.values):
        return ()
    solution = _chart("解", "第幾個未知數", [("解", x)])
    if kind is Kind.SOLVE:
        return (solution,)
    place = "第幾個方程式"
    computed = Variable("計算值", b.values - residual.values, b.unit, b.time, b.temperature)
    fitted = _chart("資料與計算值", place, [("b", b), ("A x", computed)])
    return (fitted, _chart("殘差", place, [("殘差", residual)]), solution)


# --- 特徵值與分解 ---


def _eigen(a: Variable) -> Outcome:
    done = eigen(a)
    values, vectors = done.values, done.vectors
    note = f"由「{a.name}」計算"
    titles = (
        "編號",
        labelled("特徵值", values.unit),
        "計算誤差約",
        "條件數",
        *_columns(vectors, "向量的元素 {}", ""),
    )
    cells = _cells(vectors.values.T)
    rows = tuple(
        (
            str(i + 1),
            _text(values.values[i]),
            f"{done.uncertainty[i]:.2g}",
            _size(done.conditions[i]),
            *cells[i],
        )
        for i in range(len(cells))
    )
    kind = "對稱的矩陣" if done.symmetric else "不對稱的矩陣"
    charts = [_eigenvalue_chart(values, done.uncertainty)]
    if np.isrealobj(vectors.values):
        charts.append(_chart("特徵向量", "第幾個元素", [("向量", vectors)], joined=True))
    return Outcome(
        (named(values, f"{a.name}_特徵值", note), named(vectors, f"{a.name}_特徵向量", note)),
        tuple(charts),
        titles,
        rows,
        (f"{kind}，共 {len(values.values)} 個特徵值", *done.notes, *_omitted(vectors)),
    )


def _eigenvalue_chart(values: Variable, uncertainty: np.ndarray) -> Chart:
    """有複數時畫在複數平面，否則依編號畫出大小。"""
    if np.isrealobj(values.values):
        return _chart("特徵值", "第幾個", [("特徵值", values)])
    # 實部只是捨入誤差時當成 0，否則橫軸會放大到只看得見誤差。
    real = np.where(np.abs(values.values.real) <= uncertainty, 0.0, values.values.real)
    order = np.argsort(real, kind="stable")
    return Chart(
        (Trace("特徵值", real[order], values.values.imag[order], marks=True),),
        labelled("實部", values.unit),
        labelled("虛部", values.unit),
        title="特徵值",
    )


def _decomposition(a: Variable, kind: Kind) -> Outcome:
    function, names, formula = _FACTORS[kind]
    done = function(a)
    note = f"由「{a.name}」計算，{kind.value}，{formula}"
    rows: list[tuple[str, ...]] = []
    width = min(_MOST_COLUMNS, max(_flat(f.values).shape[1] for f in done.factors))
    # 每個因子都要看得到，因此平分表格的列數。
    limit = _MOST_ROWS // len(done.factors)
    for factor in done.factors:
        for i, cells in enumerate(_cells(factor.values, limit)):
            blank = ("",) * (width - len(cells))
            rows.append((labelled(factor.name, factor.unit), str(i + 1), *cells, *blank))
    charts = ()
    if kind is Kind.SVD:
        s = done.factors[1].values
        charts = (
            _chart("奇異值", "第幾個", [("奇異值", done.factors[1])], bool(s[0] > _WIDE * s[-1])),
        )
    omitted = {note: None for f in done.factors for note in _omitted(f, limit)}
    return Outcome(
        tuple(named(f, f"{a.name}_{f.name}", note) for f in done.factors),
        charts,
        ("因子", "列", *(str(j + 1) for j in range(width))),
        tuple(rows),
        (f"{formula}；秩 {done.rank}，條件數 {_size(done.condition)}", *done.notes, *omitted),
    )


# --- 圖與表格 ---


def _flat(values: np.ndarray) -> np.ndarray:
    """向量當成一欄。"""
    return values.reshape(len(values), -1)


def _chart(
    title: str,
    place: str,
    given: list[tuple[str, Variable]],
    logarithmic: bool | None = None,
    *,
    joined: bool = False,
) -> Chart:
    """每一欄一組資料，橫軸是時間或由 1 開始的編號 ``place``。

    編號之間沒有資料，因此只畫點；``joined`` 表示仍連成線，用來看出整體的形狀。
    """
    traces = []
    for name, variable in given:
        columns = _flat(variable.values).T
        timed = variable.time is not None
        x = variable.time if timed else np.arange(1.0, len(variable.values) + 1)
        marks = len(x) == 1 or (not timed and not joined and len(x) <= MOST_MARKS)
        for j, y in enumerate(columns[:_MOST_TRACES], 1):
            label = f"{name} {j}" if len(columns) > 1 else name
            traces.append(Trace(label, x, y, marks=marks))
    first = given[0][1]
    label = "時間 (s)" if first.time is not None else place
    return Chart(tuple(traces), label, labelled(title, first.unit), logarithmic, title)


def _columns(variable: Variable, pattern: str, single: str) -> list[str]:
    """表格中各欄的標題；只有一欄時使用 ``single``。"""
    count = _flat(variable.values).shape[1]
    if count == 1 and single:
        return [labelled(single, variable.unit)]
    names = (pattern.format(j + 1) for j in range(min(count, _MOST_COLUMNS)))
    return [labelled(name, variable.unit) for name in names]


def _cells(values: np.ndarray, limit: int = _MOST_ROWS) -> list[tuple[str, ...]]:
    return [tuple(_text(value) for value in row) for row in _flat(values)[:limit, :_MOST_COLUMNS]]


def _text(value: Any) -> str:
    value = value + 0.0  # 不顯示 -0
    if isinstance(value, complex):
        return f"{value.real:.6g}{value.imag:+.6g}j"
    return number(value)


def _size(value: float) -> str:
    return f"{value:.3g}" if np.isfinite(value) else "無限大"


def _omitted(variable: Variable, limit: int = _MOST_ROWS) -> tuple[str, ...]:
    rows, columns = _flat(variable.values).shape
    if rows <= limit and columns <= _MOST_COLUMNS:
        return ()
    return ("表格只列出一部分，加入工作區的變數包含全部的數值",)


def _not_drawn(x: Variable, residual: Variable) -> tuple[str, ...]:
    if np.iscomplexobj(x.values) or np.iscomplexobj(residual.values):
        return ("結果是複數，沒有畫成圖",)
    if max(_flat(v.values).shape[1] for v in (x, residual)) > _MOST_TRACES:
        return (f"圖只畫出前 {_MOST_TRACES} 欄",)
    return ()


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: LinearSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    a, kind = variable, settings.kind
    if kind in EQUATIONS:
        b = _right_side(settings)
        name = _solution_name(a, b)
        names = [name, f"{name}_殘差"]
        script = Script(a, names, [b])
        if kind is Kind.SOLVE:
            call = script.call(solve, a.name, b.name, name=name)
        else:
            options = {"minimum_norm": True} if settings.minimum_norm else {}
            call = script.call(least_squares, a.name, b.name, name=name, **options)
        found = [".x", ".residual"]
    elif kind is Kind.EIGEN:
        names = [f"{a.name}_特徵值", f"{a.name}_特徵向量"]
        script = Script(a, names)
        call = script.call(eigen, a.name)
        found = [".values", ".vectors"]
    else:
        function, factors, _ = _FACTORS[kind]
        names = [f"{a.name}_{factor}" for factor in factors]
        script = Script(a, names)
        call = script.call(function, a.name)
        found = [f".factors[{i}]" for i in range(len(names))]
    result = script.temporary("result")
    script.add(f"{result} = {call}")
    for name, field in zip(names, found, strict=True):
        script.add(f"{name} = {result}{field}")
    script.add(f"print({names[0]}.values, {names[0]}.unit)")
    script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
