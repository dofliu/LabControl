"""狀態回授：由希望的極點位置（極點配置）或權重（LQR）求增益，可以加上積分控制。

控制器是 ``u = -K x + N r``，加上積分時是 ``u = -K x + Ki ∫(r - y) dt``，其中 r 是命令。
離散系統的積分是 ``xi[k+1] = xi[k] + 取樣週期 × (r[k] - y[k])``。使用前須能量測或估計全部的狀態。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import scipy.linalg
import scipy.signal

from labcontrol.analysis.frequency import Margins, margins
from labcontrol.analysis.interconnection import _by_states, _listed, structure
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _balanced,
    _check_order,
    _checkpoints,
    _frozen,
    _numbers,
    _roots_of,
    _written,
)

_SINGULAR = 1e-10  # 判斷輸出能否停在任意的命令時，視為 0 的相對大小
_PLACED = 1e-6  # 特徵多項式允許的相對差距
_SYMMETRIC = 1e-9
_ROUNDING = 1e-12  # 權重的特徵值低於最大值的這個比例時，視為 0
_RESIDUAL = 1e-8  # 黎卡提方程式允許的相對殘差
_LOW_PHASE = 30.0  # 相位裕度（度）低於這個值時提醒


@dataclass(frozen=True, eq=False)
class StateFeedback:
    """``gain`` 是 K，每個輸入一列、每個狀態一行，單位是輸入的單位除以狀態的單位。

    ``tracked`` 是跟隨命令的輸出編號。沒有積分時 ``reference_gain`` 是 N，使輸出最後等於命令；
    有積分時是 None，改由 ``integral_gain``（Ki）消除誤差。

    ``cost_matrix`` 與 ``residual`` 只有 LQR 才有，狀態的順序是受控體的狀態，之後是誤差的積分。
    """

    plant: LinearSystem
    gain: np.ndarray
    tracked: tuple[int, ...]
    reference_gain: np.ndarray | None
    integral_gain: np.ndarray | None
    cost_matrix: np.ndarray | None
    residual: float | None  # 黎卡提方程式的殘差和各項大小的比值
    _notes: tuple[str, ...]

    @cached_property
    def closed_loop(self) -> LinearSystem:
        """由命令 r 到受控體的全部輸出。"""
        a, b, c, d = self._matrices
        k = self._whole_gain
        enter, direct = self._command
        return self._system(a - b @ k, enter, c - d @ k, d @ direct)

    @cached_property
    def control(self) -> LinearSystem:
        """由命令 r 到控制器的輸出 u，用來檢查致動器是否足夠。"""
        a, b, _, _ = self._matrices
        k = self._whole_gain
        enter, direct = self._command
        return self._system(a - b @ k, enter, -k, direct)

    @cached_property
    def disturbance(self) -> LinearSystem:
        """命令是 0 時，由加在受控體輸入端的干擾到全部輸出。"""
        a, b, c, d = self._matrices
        k = self._whole_gain
        return self._system(a - b @ k, b, c - d @ k, d)

    @cached_property
    def open_loop(self) -> LinearSystem:
        """在受控體的輸入端切開的迴路，以負回授接回時就是閉迴路。"""
        a, b, _, _ = self._matrices
        return self._system(a, b, self._whole_gain, np.zeros((b.shape[1], b.shape[1])))

    @property
    def poles(self) -> np.ndarray:
        """閉迴路的全部極點，包含積分。"""
        return self.disturbance.poles

    @cached_property
    def margins(self) -> Margins | None:
        """在受控體的輸入端的裕度。多個輸入時沒有單一的裕度，是 None。"""
        return margins(self.open_loop) if self.plant.inputs == 1 else None

    @cached_property
    def plant_states(self) -> LinearSystem:
        """輸出改成全部狀態的受控體，模擬時供給狀態回授需要的狀態。"""
        a, b, n = self.plant.a, self.plant.b, self.plant.order
        return self._system(a, b, np.eye(n), np.zeros((n, self.plant.inputs)))

    @cached_property
    def notes(self) -> tuple[str, ...]:
        notes = list(self._notes)
        if not self._whole_gain.any():
            notes.append("增益全部是 0：不需要控制就已經符合，控制器沒有作用")
            return tuple(notes)
        try:
            found = self.margins
        except LinearSystemError as error:  # 階數較高且極點相差很多倍時
            notes.append(f"不能計算裕度：{error.reason}")
            return tuple(notes)
        if found is not None and abs(found.phase_margin) < _LOW_PHASE:
            # 負值表示相位超前時先到達界線，同樣以大小判斷
            notes.append(
                f"相位裕度只有 {abs(found.phase_margin):.3g} 度，"
                "延遲或模型的誤差容易使系統不穩定；把極點移近原本的位置，或改用 LQR"
            )
        return tuple(notes)

    def cost(self, initial: Any) -> float:
        """命令是 0、由 ``initial`` 的狀態開始時，LQR 的成本。沒有填積分的部分時當成 0。"""
        if self.cost_matrix is None:
            raise LinearSystemError("極點配置沒有成本", fix="改用 lqr 的結果")
        x = np.atleast_1d(_numbers("初始狀態", initial))
        n, whole = self.plant.order, len(self.cost_matrix)
        if x.ndim != 1 or len(x) not in (n, whole):
            raise LinearSystemError(
                f"初始狀態有 {x.size} 個數字，系統有 {n} 個狀態", fix="每個狀態填入一個數字"
            )
        x = np.pad(x, (0, whole - len(x)))
        return float(x @ self.cost_matrix @ x)

    @property
    def _whole_gain(self) -> np.ndarray:
        if self.integral_gain is None:
            return self.gain
        return np.hstack([self.gain, -self.integral_gain])

    @cached_property
    def _matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        chosen = self.tracked if self.integral_gain is not None else ()
        return _with_integrals(self.plant, chosen)

    @property
    def _command(self) -> tuple[np.ndarray, np.ndarray]:
        """命令對狀態與對 u 的直接影響。"""
        if self.integral_gain is not None:
            count = len(self.tracked)
            enter = np.zeros((self.plant.order + count, count))
            enter[self.plant.order :] = (self.plant.sample_time or 1.0) * np.eye(count)
            return enter, np.zeros((self.plant.inputs, count))
        if self.reference_gain is None:
            raise LinearSystemError(
                "沒有指定要跟隨命令的輸出", fix="以 tracked 指定輸出的編號，例如 tracked=0"
            )
        return self.plant.b @ self.reference_gain, self.reference_gain

    def _system(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> LinearSystem:
        period = self.plant.sample_time
        return LinearSystem(_frozen(a), _frozen(b), _frozen(c), _frozen(d), period)


# --- 設計 ---


def place_poles(
    system: LinearSystem,
    poles: Iterable[complex],
    tracked: int | Sequence[int] | None = None,
    integral: bool = False,
) -> StateFeedback:
    """使閉迴路的極點位於指定的位置，個數等於狀態的個數，有積分時再加上 ``tracked`` 的個數。

    連續系統填 s 平面的位置，離散系統填 z 平面的位置，``z = exp(s × 取樣週期)``。
    ``tracked`` 是跟隨命令的輸出編號，不填時是全部的輸出（不多於輸入的個數時）。
    多個輸入時符合的增益不只一組，選擇對模型誤差較不敏感的一組；同一個極點不能重複超過輸入的個數。
    """
    _check(system)
    if not isinstance(integral, bool):
        raise LinearSystemError(f"integral 是 {integral!r}", fix="填入 True 或 False")
    fixed = structure(system).uncontrollable
    if fixed:
        fix = "先移除相消的部分，或改用 LQR，它不改變這些極點"
        if any(m.stability is not Stability.STABLE for m in fixed):
            fix = "改變輸入的位置，或增加輸入"
        raise LinearSystemError(f"輸入無法改變極點 {_listed(fixed)}，不能移到其他位置", fix=fix)
    chosen, notes = _tracked(system, tracked, integral)
    a, b, _, _ = _with_integrals(system, chosen if integral else ())
    extra = f"，另有 {len(chosen)} 個誤差的積分" if integral else ""
    wanted = _wanted(system, poles, len(a), extra)
    gain = _placed(a, b, wanted, system.sample_time)
    if system.inputs > 1:
        notes.append("輸入不只一個，符合這些極點的增益不只一組，這是對模型誤差較不敏感的一組")
    return _result(system, gain, chosen, integral, notes)


def lqr(
    system: LinearSystem,
    state_weight: Any,
    input_weight: Any,
    tracked: int | Sequence[int] | None = None,
    integral_weight: Any = None,
) -> StateFeedback:
    """使成本最小的狀態回授，連續系統的成本是 ``∫(xᵀ Q x + uᵀ R u) dt``，離散系統是各次取樣的總和。

    ``state_weight`` 是 Q，``input_weight`` 是 R，可以是矩陣、對角線的數字，或全部相同的一個數字。
    填入 ``integral_weight`` 時加上積分控制，它是 ``tracked`` 各輸出的誤差積分的權重。
    """
    _check(system)
    integral = integral_weight is not None
    found = structure(system)
    if not found.stabilizable:
        raise LinearSystemError(found.notes[0], fix="改變輸入的位置，或增加輸入")
    q = _weight("狀態的權重 Q", state_weight, system.order)
    r = _weight("輸入的權重 R", input_weight, system.inputs, positive=True)
    chosen, notes = _tracked(system, tracked, integral)
    if integral:
        extra = _weight("積分的權重 Qi", integral_weight, len(chosen))
        q = scipy.linalg.block_diag(q, extra)
    a, b, _, _ = _with_integrals(system, chosen if integral else ())
    root = _square_root(q)
    period = system.sample_time
    unseen = structure(LinearSystem(a, b, root, np.zeros((len(root), b.shape[1])), period))
    stuck = [m for m in unseen.unobservable if m.stability is Stability.MARGINAL]
    if stuck:
        raise LinearSystemError(
            f"極點 {_listed(stuck)} 不會自行衰減，權重卻看不到它，因此沒有使它穩定的最佳解",
            fix="增加對應的狀態或積分的權重，使它大於 0",
        )
    gain, cost, residual = _riccati(a, b, root, r, period)
    if found.uncontrollable:
        notes.append(f"輸入無法改變極點 {_listed(found.uncontrollable)}，它們會自行衰減，位置不變")
    return _result(system, gain, chosen, integral, notes, cost, residual)


def feedback_with_gain(
    system: LinearSystem,
    gain: Any,
    tracked: int | Sequence[int] | None = None,
    integral_gain: Any = None,
) -> StateFeedback:
    """使用已知的增益，例如先前的設計結果，用來檢查裕度或和估計器組合。

    ``gain`` 是 K，每個輸入一列、每個狀態一行；``integral_gain`` 是 Ki，每個輸入一列，
    每個 ``tracked`` 的輸出一行。
    """
    _check(system)
    integral = integral_gain is not None
    chosen, notes = _tracked(system, tracked, integral)
    k = _sized("狀態的增益", gain, (system.inputs, system.order), "狀態")
    if integral:
        ki = _sized("積分的增益", integral_gain, (system.inputs, len(chosen)), "跟隨命令的輸出")
        k = np.hstack([k, -ki])
    a, b, _, _ = _with_integrals(system, chosen if integral else ())
    closed = LinearSystem(a - b @ k, b, k, np.zeros((len(k), len(k))), system.sample_time)
    if not closed.stable:
        raise LinearSystemError(
            "這組增益不能使系統穩定", fix="確認增益是由相同的系統設計，而且正負號與輸出的順序正確"
        )
    return _result(system, k, chosen, integral, notes)


def _sized(name: str, value: Any, shape: tuple[int, int], column: str) -> np.ndarray:
    matrix = np.atleast_2d(_numbers(name, value))
    if matrix.shape != shape:
        raise LinearSystemError(
            f"{name}的大小是 {'×'.join(map(str, matrix.shape))}，應為 {shape[0]}×{shape[1]}",
            fix=f"每個輸入一列、每個{column}一行",
        )
    return matrix


def _result(
    system: LinearSystem,
    gain: np.ndarray,
    chosen: tuple[int, ...],
    integral: bool,
    notes: list[str],
    cost: np.ndarray | None = None,
    residual: float | None = None,
) -> StateFeedback:
    n = system.order
    k = gain[:, :n]
    reference = None
    if chosen and not integral:
        states, inputs = _steady(system, chosen)
        reference = _frozen(inputs + k @ states)
    result = StateFeedback(
        system,
        _frozen(k),
        chosen,
        reference,
        _frozen(-gain[:, n:]) if integral else None,
        None if cost is None else _frozen(cost),
        residual,
        tuple(notes),
    )
    if not result.disturbance.stable:
        raise LinearSystemError(
            "求得的增益不能確定使系統穩定，受捨入誤差影響",
            fix="檢查係數與單位；離散系統的取樣可能太快",
        )
    return result


# --- 命令 ---


def _tracked(
    system: LinearSystem, value: int | Sequence[int] | None, integral: bool
) -> tuple[tuple[int, ...], list[str]]:
    """跟隨命令的輸出。沒有指定而又做不到時，只說明原因，仍可求回授的增益。"""
    explicit = value is not None or integral
    chosen = _outputs(system, value, "跟隨命令的輸出")
    reason = ""
    if len(chosen) > system.inputs:
        reason = f"要跟隨命令的輸出有 {len(chosen)} 個，輸入只有 {system.inputs} 個，不能各自控制"
        fix = "選擇不多於輸入個數的輸出"
    elif _steady(system, chosen) is None:
        reason = "輸入固定時，輸出不能停在任意的命令：受控體在頻率 0 有零點，或這些輸出互相有關"
        fix = "選擇其他的輸出，例如位置而不是速度"
    if not reason:
        return chosen, []
    if explicit:
        raise LinearSystemError(reason, fix=fix)
    return (), [f"沒有計算命令的倍率：{reason}"]


def _outputs(system: LinearSystem, value: int | Sequence[int] | None, name: str) -> tuple[int, ...]:
    """輸出的編號，不填時是全部。"""
    if value is None:
        return tuple(range(system.outputs))
    items = [value] if isinstance(value, (int, np.integer)) else value
    try:
        chosen = tuple(items)
    except TypeError:
        chosen = ()
    whole = all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in chosen)
    if not chosen or not whole or len(set(chosen)) != len(chosen):
        raise LinearSystemError(
            f"{name} {value!r} 不合規定", fix="填入輸出的編號，例如 0 或 [0, 1]"
        )
    for index in chosen:
        system.channel(int(index))  # 檢查編號
    return tuple(int(i) for i in chosen)


def _steady(system: LinearSystem, chosen: tuple[int, ...]) -> Any:
    """輸出停在命令時的狀態與輸入，每個命令一行；做不到時是 None。

    受控體本身有積分時也成立，因為由聯立方程式求解，不經過穩態增益。
    """
    n, rows = system.order, list(chosen)
    shifted = system.a - system._origin * np.eye(n)
    a, b, c, d, scaling = _balanced(shifted, system.b, system.c[rows], system.d[rows])
    u, s, vh = np.linalg.svd(np.block([[a, b], [c, d]]), full_matrices=False)
    if s[-1] <= _SINGULAR * s[0]:
        return None
    m = system.inputs
    # 命令的大小也依輸出的倍率調整
    wanted = np.vstack([np.zeros((n, len(rows))), np.diag(1 / scaling[n + m :])])
    solved = (vh.T @ ((u.T @ wanted) / s[:, None])) * scaling[: n + m, None]
    return solved[:n], solved[n:]


def _with_integrals(
    system: LinearSystem, chosen: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把 ``chosen`` 的誤差積分加在狀態的最後，命令是 0。"""
    n, count, rows = system.order, len(chosen), list(chosen)
    _check_order(n + count)
    step = -(system.sample_time or 1.0)
    a = np.zeros((n + count, n + count))
    a[:n, :n], a[n:, :n] = system.a, step * system.c[rows]
    a[n:, n:] = system._origin * np.eye(count)
    b = np.vstack([system.b, step * system.d[rows]])
    return a, b, np.hstack([system.c, np.zeros((system.outputs, count))]), system.d


# --- 極點配置 ---


def _wanted(
    system: LinearSystem, poles: Iterable[complex], count: int, extra: str = ""
) -> np.ndarray:
    """檢查希望的極點：個數、共軛成對，而且穩定。"""
    wanted = _roots_of("極點", poles)
    if len(wanted) != count:
        raise LinearSystemError(
            f"填入 {len(wanted)} 個極點，系統有 {system.order} 個狀態{extra}",
            fix=f"填入 {count} 個極點",
        )
    outside = wanted[wanted.real >= 0] if system.continuous else wanted[np.abs(wanted) >= 1]
    if len(outside):
        raise LinearSystemError(
            f"極點 {_written(outside[0], pair=True)} 不穩定",
            fix="連續系統的實部須小於 0"
            if system.continuous
            else "離散系統的大小須小於 1；由 s 平面的位置以 exp(s × 取樣週期) 換算",
        )
    return wanted


def _placed(
    a: np.ndarray,
    b: np.ndarray,
    poles: np.ndarray,
    period: float | None,
    channel: str = "輸入",
    other: str = "LQR",
) -> np.ndarray:
    """``channel`` 與 ``other`` 只用於錯誤訊息；觀測器以轉置的矩陣呼叫，對應的是量測。"""
    n = len(a)
    scaled = scipy.linalg.matrix_balance(a, permute=False, separate=True)[1][0]
    az, bz, _, of_input, _ = _by_states(a, b, np.zeros((1, n)))
    with np.errstate(all="ignore"):
        if b.shape[1] == 1:
            k = _single_input(az, bz[:, 0], poles)
        else:
            k = _several_inputs(az, bz, poles, channel)
        gain = k / of_input[:, None] / scaled
        # 重複的極點對誤差很敏感，因此比較特徵多項式的值，不直接比較極點。
        points = _checkpoints(np.zeros(0), poles, period)
        ratio = np.ones(len(points), complex)
        if np.isfinite(k).all():
            closed = np.linalg.eigvals(az - bz @ k)
            for found, wanted in zip(closed, poles, strict=True):
                ratio = ratio * (points - found) / (points - wanted)
    if not np.isfinite(gain).all() or not (np.abs(ratio - 1) <= _PLACED).all():
        raise LinearSystemError(
            "受捨入誤差影響，閉迴路的極點和指定的位置不符",
            fix="使極點靠近原本的位置，或不要相差太多倍；離散系統可以延長取樣週期；"
            f"也可以改用 {other}",
        )
    return gain


def _single_input(a: np.ndarray, b: np.ndarray, poles: np.ndarray) -> np.ndarray:
    """Ackermann 公式，但在海森堡形式逐一乘上各極點的因式，不計算 A 的高次方。"""
    n = len(a)
    whole = np.zeros((n + 1, n + 1))
    whole[1:, 0], whole[1:, 1:] = b, a
    form, basis = scipy.linalg.hessenberg(whole, calc_q=True)
    links = np.diag(form, -1)  # 依序是輸入到第一個狀態、第一個到第二個…
    form, basis = form[1:, 1:], basis[1:, 1:]
    row = np.eye(n)[-1]
    left = list(links)
    for pole in poles:
        if pole.imag < 0:
            continue
        row, before = row @ form - pole.real * row, row
        row = row / left.pop()
        if pole.imag:
            row = row @ form - pole.real * row + pole.imag**2 * before / links[len(left)]
            row = row / left.pop()
    return (row @ basis.T)[None]


def _several_inputs(a: np.ndarray, b: np.ndarray, poles: np.ndarray, channel: str) -> np.ndarray:
    # 先把作用相同的輸入合併；SciPy 在輸入的個數多於獨立的作用時可能找不到解。
    u, s, vh = np.linalg.svd(b, full_matrices=False)
    rank = int(np.count_nonzero(s > _SINGULAR * s[0]))
    b, spread = u[:, :rank] * s[:rank], vh[:rank].T
    if rank == 1:
        return spread @ _single_input(a, b[:, 0], poles)
    values, counts = np.unique(poles, return_counts=True)
    if counts.max() > rank:
        worst = values[counts.argmax()]
        raise LinearSystemError(
            f"極點 {_written(worst, pair=True)} 重複 {counts.max()} 次，"
            f"超過有獨立作用的{channel}個數 {rank}",
            fix="使極點稍微分開，例如 -2、-2.1、-2.2",
        )
    with warnings.catch_warnings():  # 沒有完全收斂時只是不夠不敏感，極點另外檢查
        warnings.simplefilter("ignore")
        try:
            return spread @ scipy.signal.place_poles(a, b, poles).gain_matrix
        except (ValueError, np.linalg.LinAlgError):
            return np.full((len(spread), len(a)), np.nan)


# --- LQR ---


def _weight(
    name: str, value: Any, size: int, positive: bool = False, reason: str = ""
) -> np.ndarray:
    matrix = _numbers(name, value)
    if matrix.ndim == 0:
        matrix = matrix * np.eye(size)
    elif matrix.ndim == 1:
        matrix = np.diag(matrix)
    if matrix.shape != (size, size):
        raise LinearSystemError(
            f"{name} 的大小是 {matrix.shape[0]}×{matrix.shape[1]}，應為 {size}×{size}",
            fix=f"填入一個數字、{size} 個對角線的數字，或 {size}×{size} 的矩陣",
        )
    # 各項的單位可能不同，先使對角線是 1 再判斷。
    diagonal = np.diag(matrix)
    kind = "大於 0" if positive else "不小於 0"
    wrong = LinearSystemError(
        f"{name} 不合規定，" + (reason or f"它使成本可能{'不增加' if positive else '是負值'}"),
        fix=f"對角線的數字須{kind}；有其他元素時，矩陣的特徵值也須{kind}",
    )
    if (diagonal < 0).any():
        raise wrong
    scale = np.where(diagonal > 0, np.sqrt(diagonal), 1.0)
    scaled = matrix / scale[:, None] / scale
    if np.abs(scaled - scaled.T).max() > _SYMMETRIC * max(1.0, np.abs(scaled).max()):
        raise LinearSystemError(f"{name} 不是對稱的矩陣", fix="使第 i 列第 j 行等於第 j 列第 i 行")
    least = float(np.linalg.eigvalsh((scaled + scaled.T) / 2)[0])
    if least < -_ROUNDING * size or (positive and least <= _ROUNDING * size):
        raise wrong
    return (matrix + matrix.T) / 2


def _square_root(q: np.ndarray) -> np.ndarray:
    """``F``，使 ``Fᵀ F = Q``。"""
    scale = np.sqrt(np.diag(q))
    safe = np.where(scale > 0, scale, 1.0)
    values, vectors = np.linalg.eigh(q / safe[:, None] / safe)
    values[values <= _ROUNDING * len(q)] = 0.0
    return np.sqrt(values)[:, None] * vectors.T * scale


def _riccati(
    a: np.ndarray,
    b: np.ndarray,
    root: np.ndarray,
    r: np.ndarray,
    period: float | None,
    weights: str = "權重",
) -> tuple[np.ndarray, np.ndarray, float]:
    """調整狀態與輸入的大小後求解，再以牛頓法修正一次。"""
    n = len(a)
    of_input = 1 / np.sqrt(np.diag(r))
    r = r * of_input[:, None] * of_input
    b = b * of_input
    scale = _balanced(a, b, root, np.zeros((len(root), b.shape[1])))[4][:n]
    a, b, root = a * scale / scale[:, None], b / scale[:, None], root * scale
    failed = LinearSystemError(
        "求解黎卡提方程式時受捨入誤差影響，沒有可靠的結果",
        fix=f"檢查係數、單位與{weights}是否相差太多倍；離散系統的取樣可能太快",
    )
    # 各狀態再一起乘上相同的倍率，使輸入與權重的大小相近；相差很多時 SciPy 無法求解。
    sizes = float(np.linalg.norm(b)), float(np.linalg.norm(root))
    even = 2.0 ** round(math.log2(sizes[0] / sizes[1]) / 2) if min(sizes) > 0 else 1.0
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for more in (even, even / 1024, even * 1024, 1.0):
        found = _solved(a, b / more, root * more, r, period)
        if found is not None and (best is None or found[0] < best[0]):
            best = found[0], found[1], found[2] / more
            overall = more
        if best is not None and best[0] <= _RESIDUAL:
            break
    if best is None or best[0] > _RESIDUAL:
        raise failed
    error, p, k = best
    with np.errstate(all="ignore"):
        gain = k * of_input[:, None] / scale
        cost = p / overall**2 / scale[:, None] / scale
    if not (np.isfinite(gain).all() and np.isfinite(cost).all()):
        raise failed
    return gain, cost, error


def _solved(
    a: np.ndarray, b: np.ndarray, root: np.ndarray, r: np.ndarray, period: float | None
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """相對殘差、黎卡提方程式的解與增益；求解失敗時是 None。"""
    q = root.T @ root

    def gain_from(p: np.ndarray) -> np.ndarray:
        if period is None:
            return np.linalg.solve(r, b.T @ p)
        return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)

    def residual(p: np.ndarray, k: np.ndarray) -> float:
        if period is None:
            terms = [a.T @ p, p @ a, q, -k.T @ r @ k]
        else:
            terms = [a.T @ p @ a, -p, q, -a.T @ p @ b @ k]
        size = sum(float(np.linalg.norm(t)) for t in terms)
        return float(np.linalg.norm(sum(terms))) / size if size else 0.0

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    solve = scipy.linalg.solve_continuous_are if period is None else scipy.linalg.solve_discrete_are
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 結果的準確度由殘差檢查
        try:
            p = solve(a, b, q, r)
            for _ in range(3):
                k = gain_from(p)
                error = residual(p, k)
                if not math.isfinite(error) or (best is not None and error >= best[0]):
                    break
                best = error, p, k
                closed, load = a - b @ k, q + k.T @ r @ k
                if period is None:
                    p = scipy.linalg.solve_continuous_lyapunov(closed.T, -load)
                else:
                    p = scipy.linalg.solve_discrete_lyapunov(closed.T, load)
                p = (p + p.T) / 2
        except (np.linalg.LinAlgError, ValueError):
            pass
    return best


def _check(system: LinearSystem, use: str = "狀態回授") -> None:
    if not isinstance(system, LinearSystem):
        raise LinearSystemError(
            f"{system!r} 不是線性系統", fix="以 transfer_function 或 state_space 建立"
        )
    if not system.order:
        raise LinearSystemError(f"系統沒有狀態，不能使用{use}", fix="填入有動態的受控體")
