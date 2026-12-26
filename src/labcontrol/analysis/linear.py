"""線性代數：聯立方程式、最小平方、特徵值與矩陣分解。

輸入與結果都是工作區的 ``Variable``，單位隨計算推導。結果不可靠時不悄悄給出數字：
無法決定的解會拒絕，條件數不佳則寫在 ``notes``。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature, combined_unit, conversion, is_temperature

_EPSILON = float(np.finfo(np.float64).eps)
_ILL_CONDITIONED = 1e6  # 達到這個條件數時提醒；常見的量測資料只有 3 到 5 位有效數字
_MAX_LISTED = 8


class MatrixError(LabControlError):
    """矩陣不能用於這項計算，或沒有唯一的結果。"""


@dataclass(frozen=True, eq=False)
class Solution:
    """方程式 ``A x = b`` 的解；``residual`` 是 ``b - A x``。

    ``condition`` 是 A 的條件數（2-範數）。``scaled_condition`` 是調整各列各欄的大小之後的條件數，
    和各量使用什麼單位無關，用來判斷解是否可靠。
    """

    x: Variable
    residual: Variable
    rank: int
    condition: float
    scaled_condition: float
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Eigen:
    """特徵值與特徵向量，``vectors`` 的第 i 欄對應 ``values`` 的第 i 個。

    依實部、再依虛部由小到大排列。特徵向量的長度是 1，絕對值最大的元素是正實數。

    ``conditions`` 是各特徵值的條件數：1 表示最不受資料誤差影響，愈大愈敏感。
    ``uncertainty`` 是由它估計的計算誤差，單位和特徵值相同，不包含資料本身的誤差。
    特徵值接近重複時，這個估計偏大。
    """

    values: Variable
    vectors: Variable
    symmetric: bool
    conditions: np.ndarray
    uncertainty: np.ndarray
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Decomposition:
    """矩陣分解的各個因子，順序見各函式的說明。``condition`` 與 ``rank`` 屬於原本的矩陣。"""

    factors: tuple[Variable, ...]
    rank: int
    condition: float
    notes: tuple[str, ...]


def solve(a: Variable, b: Variable, name: str = "x") -> Solution:
    """解聯立方程式 ``A x = b``，A 是方陣。

    b 是向量、矩陣（每一欄各解一次），或每個時刻一個向量的時間序列（每個時刻各解一次）。
    A 是奇異矩陣，或以浮點數無法和奇異矩陣區分時拒絕。
    """
    matrix = _square(a)
    right, per_time = _right_side(a, b)
    notes: list[str] = []
    rows = _exponents(matrix, axis=1)
    scaled = _scale(matrix, rows[:, None])
    columns = _exponents(scaled, axis=0)
    scaled = _scale(scaled, columns)
    _, s, vh = scipy.linalg.svd(scaled)
    rank = _rank(s, scaled.shape)
    if rank < len(matrix):
        raise MatrixError(
            f"「{a.name}」是奇異矩陣（秩 {rank}，少於 {len(matrix)}），沒有唯一解："
            f"{_dependent(vh[rank:])}",
            fix="檢查方程式是否重複或漏寫；確定要由其中取一組解時，改用最小平方並指定 minimum_norm",
        )
    with np.errstate(over="ignore", invalid="ignore"):
        x = scipy.linalg.lu_solve(
            scipy.linalg.lu_factor(scaled), _scale(right, rows[:, None]), check_finite=False
        )
        x = _scale(x, columns[:, None])
    adjusted = float(s[0] / s[-1])
    if adjusted >= _ILL_CONDITIONED:
        digits = int(-np.log10(adjusted * _EPSILON))
        notes.append(
            f"「{a.name}」的條件數不佳（調整大小後約 {adjusted:.2g}）：資料的相對誤差最多會放大約"
            f" {adjusted:.2g} 倍，計算本身約剩 {digits} 位有效數字。殘差很小不代表解是準確的"
        )
    return _solution(name, a, b, matrix, x, right, per_time, rank, adjusted, notes)


def least_squares(
    a: Variable, b: Variable, name: str = "x", *, minimum_norm: bool = False
) -> Solution:
    """求 x 使 ``b - A x`` 的平方和最小，A 的列數通常多於欄數。

    A 是常數矩陣時，b 的形式和 ``solve`` 相同。A 也可以是時間序列：每個時刻是一個方程式，
    b 必須是時刻相同的時間序列，例如由量測資料估計係數。

    資料不足以決定全部的未知數時拒絕；``minimum_norm`` 表示改取其中長度最小的解。
    """
    if a.time is None:
        matrix = _matrix(a)
    elif len(a.shape) > 1:
        raise MatrixError(
            f"「{a.name}」每個時刻是矩陣", fix="讓每個時刻是一個向量，每個元素對應一個係數"
        )
    else:
        matrix = _numbers(a)
        matrix = matrix.reshape(len(matrix), -1)
    right, per_time = _right_side(a, b)
    notes: list[str] = []
    unknowns = matrix.shape[1]
    columns = _exponents(matrix, axis=0)
    scaled = _scale(matrix, columns)
    target = right
    if len(matrix) < unknowns:  # 補上 0 = 0，使 vh 包含全部的方向
        padding = unknowns - len(matrix)
        scaled = np.vstack([scaled, np.zeros((padding, unknowns))])
        target = np.vstack([target, np.zeros((padding, target.shape[1]))])
    u, s, vh = scipy.linalg.svd(scaled, full_matrices=False)
    rank = _rank(s, scaled.shape)
    if rank < unknowns and not minimum_norm:
        raise MatrixError(
            f"資料不足以決定全部的未知數：有 {unknowns} 個未知數，「{a.name}」的秩只有 {rank}。"
            f"{_dependent(vh[rank:])}",
            fix="增加不同條件的資料或移除重複的欄；確定要取長度最小的解時，指定 minimum_norm",
        )
    with np.errstate(over="ignore", invalid="ignore"):
        x = vh[:rank].conj().T @ ((u[:, :rank].conj().T @ target) / s[:rank, None])
        if rank < unknowns:  # 還原大小後，扣除不影響方程式的方向，得到長度最小的解
            shift = columns - columns.max()
            x = _scale(x, shift[:, None])
            free, _ = np.linalg.qr(_scale(vh[rank:].conj().T, shift[:, None]))
            x = x - free @ (free.conj().T @ x)
            x = _scale(x, columns.max())
        else:
            x = _scale(x, columns[:, None])
    if rank < unknowns:
        notes.append(
            f"資料不足以決定全部的未知數（秩 {rank}，少於 {unknowns}），這是長度最小的一組解"
        )
    adjusted = float(s[0] / s[rank - 1]) if rank else np.inf
    if adjusted >= _ILL_CONDITIONED and rank:
        notes.append(
            f"「{a.name}」的條件數不佳（調整大小後約 {adjusted:.2g}）：有些欄幾乎是其他欄的組合，"
            f"資料的相對誤差可能放大 {adjusted:.2g} 倍以上，各係數不宜單獨解讀"
        )
    return _solution(name, a, b, matrix, x, right, per_time, rank, adjusted, notes)


def eigen(a: Variable) -> Eigen:
    """方陣的特徵值與特徵向量，``A v = λ v``。對稱（或 Hermitian）矩陣的特徵值一定是實數。"""
    matrix = _square(a)
    level = _exponents(matrix)
    work = _scale(matrix, level)
    difference = float(np.abs(work - work.conj().T).max())
    symmetric = difference == 0.0
    notes = []
    if symmetric:
        values, vectors = scipy.linalg.eigh(work)
        conditions = np.ones(len(values))
        size = float(np.abs(values).max())
    else:
        if difference <= 1e-9:
            notes.append(
                f"「{a.name}」和對稱矩陣只差很小的量，以不對稱的矩陣計算；"
                "應該對稱時，先換成它和轉置的平均"
            )
        # 狀態矩陣常混用不同的單位；先調整大小，條件數才不會只反映單位的選擇。
        balanced, (scaling, _) = scipy.linalg.matrix_balance(work, permute=False, separate=True)
        values, left, vectors = scipy.linalg.eig(balanced, left=True, right=True)
        with np.errstate(divide="ignore"):
            conditions = 1 / np.abs(np.sum(left.conj() * vectors, axis=0))
        size = float(np.linalg.norm(balanced))
        vectors = vectors * scaling[:, None]
        if np.isrealobj(matrix) and not np.any(values.imag):
            values, vectors = values.real, vectors.real
    order = np.lexsort((values.imag, values.real))
    values, conditions = values[order], conditions[order]
    vectors = _oriented(vectors[:, order])
    with np.errstate(over="ignore", invalid="ignore"):
        values = _scale(values, -level)
        uncertainty = _scale(conditions * _EPSILON * size, -level)
    _check_result(values, vectors)
    sensitive = np.flatnonzero(conditions >= _ILL_CONDITIONED)
    if len(sensitive):
        notes.append(
            f"第 {_listed(sensitive + 1)} 個特徵值對誤差很敏感"
            f"（條件數最大約 {conditions.max():.2g}）："
            "矩陣接近有重複的特徵值且缺少對應的特徵向量，相近的特徵值可能其實相同"
        )
    for array in (conditions, uncertainty):
        array.flags.writeable = False
    unit, temperature = _scale_unit(a)
    return Eigen(
        Variable("特徵值", values, unit, temperature=temperature),
        Variable("特徵向量", vectors, _pure(a)),
        symmetric,
        conditions,
        uncertainty,
        tuple(notes),
    )


def lu(a: Variable) -> Decomposition:
    """``A = P L U``：P 是列的交換，L 是對角線為 1 的下三角，U 是上三角。因子依序是 P、L、U。"""
    matrix = _matrix(a)
    p, lower, upper = scipy.linalg.lu(matrix)
    return _decomposition(a, matrix, (("P", p, 0), ("L", lower, 0), ("U", upper, 1)))


def qr(a: Variable) -> Decomposition:
    """``A = Q R``：Q 的各欄互相垂直且長度是 1，R 是上三角且對角線不為負。因子依序是 Q、R。"""
    matrix = _matrix(a)
    q, r = scipy.linalg.qr(matrix, mode="economic")
    signs = np.where(np.diagonal(r).real < 0, -1, 1)  # LAPACK 的對角線一定是實數，但可能為負
    q *= signs
    r *= signs[:, None]
    return _decomposition(a, matrix, (("Q", q, 0), ("R", r, 1)))


def cholesky(a: Variable) -> Decomposition:
    """``A = L Lᴴ``：L 是下三角，A 必須對稱（或 Hermitian）且正定。因子只有 L。"""
    matrix = _square(a)
    different = np.argwhere(matrix != matrix.conj().T)
    if len(different):
        i, j = different[0] + 1
        raise MatrixError(
            f"「{a.name}」不對稱：第 {i} 列第 {j} 欄和第 {j} 列第 {i} 欄不同",
            fix="改用 LU 分解；只差捨入誤差時，先換成它和轉置的平均",
        )
    try:
        lower = scipy.linalg.cholesky(matrix, lower=True)
    except np.linalg.LinAlgError as error:
        smallest = scipy.linalg.eigvalsh(matrix)[0]
        raise MatrixError(
            f"「{a.name}」不是正定矩陣，最小的特徵值約 {smallest:.3g}",
            fix="檢查矩陣的內容，或改用 LU 分解",
        ) from error
    return _decomposition(a, matrix, (("L", lower, 0.5),))


def svd(a: Variable) -> Decomposition:
    """``A = U diag(S) Vᴴ``：U 與 V 的各欄互相垂直且長度是 1，S 由大到小。因子依序是 U、S、V。"""
    matrix = _matrix(a)
    u, s, vh = scipy.linalg.svd(matrix, full_matrices=False)
    return _decomposition(a, matrix, (("U", u, 0), ("S", s, 1), ("V", vh.conj().T, 0)))


def _decomposition(
    a: Variable, matrix: np.ndarray, factors: Iterable[tuple[str, np.ndarray, float]]
) -> Decomposition:
    """``factors`` 是名稱、數值，以及該因子單位是 A 的單位的幾次方。"""
    results = []
    for name, values, power in factors:
        _check_result(values)
        if power == 1:
            unit, temperature = _scale_unit(a)
        else:
            unit = _pure(a) if power == 0 or a.unit is None else combined_unit((a.unit, power))
            temperature = None
        results.append(Variable(name, values, unit, temperature=temperature))
    s = scipy.linalg.svdvals(matrix)
    rank, condition, full = _rank(s, matrix.shape), _condition(matrix), min(matrix.shape)
    notes = []
    if rank < full:
        notes.append(f"「{a.name}」的秩是 {rank}，少於 {full}：有些列或欄是其他列或欄的組合")
    elif condition >= _ILL_CONDITIONED:
        notes.append(
            f"「{a.name}」的條件數不佳（約 {condition:.2g}），用這個分解解方程式會放大誤差；"
            "也可能只是各列或各欄的單位相差很大"
        )
    return Decomposition(tuple(results), rank, condition, tuple(notes))


def _solution(
    name: str,
    a: Variable,
    b: Variable,
    matrix: np.ndarray,
    x: np.ndarray,
    right: np.ndarray,
    per_time: bool,
    rank: int,
    adjusted: float,
    notes: list[str],
) -> Solution:
    with np.errstate(over="ignore", invalid="ignore"):
        residual = right - matrix @ x
    _check_result(x, residual)
    unit = temperature = None
    if a.unit is not None and b.unit is not None:
        unit = combined_unit((b.unit, 1), (a.unit, -1))
        if is_temperature(unit):
            temperature = Temperature.DIFFERENCE
            if b.temperature is not None:  # A 沒有單位，因此解和 b 是同一種量
                temperature = b.temperature
            else:
                notes.append(f"「{name}」的單位是 {unit}，當成溫差；是溫度時以 with_unit 指明")
    elif a.unit is not None or b.unit is not None:
        missing = a if a.unit is None else b
        notes.append(f"「{missing.name}」沒有指定單位，因此「{name}」也沒有單位")
    if per_time:
        x, residual = x.T, residual.T
    elif b.values.ndim == 1:
        x = x[:, 0]
    difference = None if b.temperature is None else Temperature.DIFFERENCE
    solved = Variable(name, x, unit, b.time if per_time else None, temperature)
    rest = residual.reshape(b.values.shape)
    return Solution(
        solved,
        Variable(f"{solved.name}_殘差", rest, b.unit, b.time, difference),
        rank,
        _condition(matrix),
        adjusted,
        tuple(notes),
    )


def _right_side(a: Variable, b: Variable) -> tuple[np.ndarray, bool]:
    """b 的數值，每一欄是一組右側；以及是否每個時刻各解一次。"""
    count = len(a.values)
    values = _numbers(b)
    if a.time is not None:
        if b.time is None or not np.array_equal(a.time, b.time):
            raise MatrixError(
                f"「{a.name}」是時間序列，「{b.name}」不是時刻相同的時間序列",
                fix="使用同一次記錄的資料，或先內插到相同的時刻",
            )
        if len(b.shape) > 1:
            raise MatrixError(f"「{b.name}」每個時刻是矩陣", fix="讓每個時刻是一個數值或向量")
        return values.reshape(count, -1), False
    if b.time is not None:
        if b.shape != (count,):
            raise MatrixError(
                f"「{b.name}」每個時刻是{_size(b.shape)}，但「{a.name}」有 {count} 列",
                fix=f"讓每個時刻是長度 {count} 的向量；每個時刻是一個方程式時，"
                f"「{a.name}」也必須是時間序列",
            )
        return values.T, True
    if values.ndim == 0 or len(values) != count:
        raise MatrixError(
            f"「{b.name}」是{_size(b.shape)}，但「{a.name}」有 {count} 列",
            fix="讓兩者的列數相同",
        )
    return values.reshape(count, -1), False


def _numbers(variable: Variable) -> np.ndarray:
    """可以計算的數值；不含 NaN、無限大、列舉與布林。"""
    values, name = variable.values, variable.name
    if values.dtype not in (np.float64, np.complex128):
        raise MatrixError(f"「{name}」不是數值", fix="先換成數值，例如以 astype(float) 轉換")
    if values.size == 0:
        raise MatrixError(f"「{name}」沒有資料", fix="選擇有資料的變數")
    bad = np.argwhere(~np.isfinite(values))
    if len(bad):
        where = "、".join(
            f"第 {i + 1} {what}" for i, what in zip(bad[0], ("列", "欄"), strict=False)
        )
        raise MatrixError(
            f"「{name}」含有 {len(bad)} 個 NaN 或無限大，第一個在{where or '唯一的值'}",
            fix="先移除或補上這些資料",
        )
    if variable.temperature is Temperature.ABSOLUTE and variable.unit is not None:
        if conversion(variable.unit, temperature=Temperature.ABSOLUTE).offset != 0.0:
            raise MatrixError(
                f"「{name}」是以 {variable.unit} 表示的溫度，零點不是絕對零度，不能直接相乘",
                fix="先以 to 換算成 K；是溫差時以 with_unit 指明",
            )
    return values


def _matrix(variable: Variable) -> np.ndarray:
    if variable.time is not None or variable.values.ndim != 2:
        kind = "時間序列" if variable.time is not None else _size(variable.shape)
        raise MatrixError(f"「{variable.name}」是{kind}，不是矩陣", fix="使用有列與欄的二維陣列")
    return _numbers(variable)


def _square(variable: Variable) -> np.ndarray:
    matrix = _matrix(variable)
    if matrix.shape[0] != matrix.shape[1]:
        raise MatrixError(
            f"「{variable.name}」是{_size(matrix.shape)}，不是方陣",
            fix="讓列數和欄數相同；方程式和未知數的數量不同時，改用最小平方",
        )
    return matrix


def _size(shape: tuple[int, ...]) -> str:
    if not shape:
        return "一個數值"
    if len(shape) == 1:
        return f"長度 {shape[0]} 的向量"
    return f" {shape[0]} 列 {shape[1]} 欄的矩陣"


def _exponents(values: np.ndarray, axis: int | None = None) -> Any:
    """乘上 2 的幾次方後，各列或各欄最大的元素在 0.5 與 1 之間；全部是 0 時不改變。

    只使用 2 的次方，因此調整大小本身沒有捨入誤差。
    """
    size = np.maximum(np.abs(values.real), np.abs(values.imag)).max(axis=axis)
    return -np.frexp(size)[1]


def _scale(values: np.ndarray, exponents: Any) -> np.ndarray:
    """乘上 2 的次方；``ldexp`` 在次方很大時也不會提早溢位。"""
    if np.iscomplexobj(values):
        result = np.empty(np.broadcast_shapes(values.shape, np.shape(exponents)), np.complex128)
        result.real = np.ldexp(values.real, exponents)
        result.imag = np.ldexp(values.imag, exponents)
        return result
    return np.ldexp(values, exponents)


def _rank(s: np.ndarray, shape: tuple[int, ...]) -> int:
    """小到和捨入誤差無法區分的奇異值視為 0。"""
    return int(np.count_nonzero(s > max(shape) * _EPSILON * s[0]))


def _condition(matrix: np.ndarray) -> float:
    s = scipy.linalg.svdvals(matrix)
    return float(s[0] / s[-1]) if s[-1] > 0 else np.inf


def _dependent(null: np.ndarray) -> str:
    """說明哪些欄互相相依；``null`` 的每一列是一個不影響方程式的方向。"""
    columns = np.flatnonzero(np.abs(null).max(axis=0) > 1e-6) + 1
    if len(columns) == 1:
        return f"第 {columns[0]} 欄全部是 0"
    return f"第 {_listed(columns)} 欄之中，有的是其他欄的組合或全部是 0"


def _listed(numbers: np.ndarray) -> str:
    text = "、".join(str(n) for n in numbers[:_MAX_LISTED])
    return text if len(numbers) <= _MAX_LISTED else f"{text} 等 {len(numbers)}"


def _oriented(vectors: np.ndarray) -> np.ndarray:
    """讓各欄的長度是 1，絕對值最大的元素是正實數，結果才不會隨程式庫的版本改變正負號。"""
    vectors = vectors / np.abs(vectors).max(axis=0)
    size = np.abs(vectors)
    first = np.argmax(size >= 1 - 1e-8, axis=0)  # 大小相同時取第一個，不受捨入誤差影響
    largest = vectors[first, np.arange(vectors.shape[1])]
    return vectors * (largest.conj() / np.abs(largest)) / np.linalg.norm(vectors, axis=0)


def _check_result(*arrays: np.ndarray) -> None:
    if not all(np.isfinite(array).all() for array in arrays):
        raise MatrixError("計算結果超出浮點數的範圍", fix="改用大小較適中的單位")


def _pure(a: Variable) -> str | None:
    """沒有單位的比例；A 沒有指定單位時也不指定。"""
    return None if a.unit is None else "1"


def _scale_unit(a: Variable) -> tuple[str | None, Temperature | None]:
    """和 A 相同的單位；溫度的大小當成溫差，因為它不再是某一點的溫度。"""
    if a.temperature is None:
        return a.unit, None
    assert a.unit is not None  # 有 temperature 時一定有單位
    return a.unit, Temperature.DIFFERENCE
