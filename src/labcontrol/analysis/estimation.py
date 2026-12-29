"""狀態估計：由輸入與量測的輸出估計全部的狀態，增益由極點位置（觀測器）或雜訊（卡爾曼濾波）決定。

連續系統是 ``x̂' = A x̂ + B u + L (y - C x̂ - D u)``。離散系統分成兩步，``x̄`` 是量測之前的預測：

- 修正：``x̂[k] = x̄[k] + M (y[k] - C x̄[k] - D u[k])``
- 預測：``x̄[k+1] = A x̂[k] + B u[k]``

合併後是 ``x̄[k+1] = A x̄[k] + B u[k] + L (y[k] - C x̄[k] - D u[k])``，其中 ``L = A M``。
``current=False`` 時沒有修正，直接以 ``x̄`` 當成估計值，計算控制器輸出時就不必等待這一次的量測。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import scipy.linalg

from labcontrol.analysis.frequency import Margins, margins
from labcontrol.analysis.interconnection import Structure, _listed, series, structure
from labcontrol.analysis.quantities import Value
from labcontrol.analysis.statefeedback import (
    _LOW_PHASE,
    _RESIDUAL,
    StateFeedback,
    _check,
    _outputs,
    _placed,
    _riccati,
    _square_root,
    _wanted,
    _weight,
)
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _frozen,
    _numbers,
    _period,
)

_NOT_COVARIANCE = "它不是變異數或共變異數"
_SHORT = 0.1  # 換算雜訊時，先以狀態變化不超過這個比例的時間計算，再逐次加倍


@dataclass(frozen=True, eq=False)
class Estimator:
    """``gain`` 是 L，每個狀態一列、每個量測一行，單位是狀態的單位除以量測的單位（連續時再除以秒）。

    ``update_gain`` 是 M，只有離散系統使用這一次的量測修正時才有。
    ``predicted_covariance`` 與 ``residual`` 只有卡爾曼濾波才有，前者是量測之前的誤差。
    """

    plant: LinearSystem
    measured: tuple[int, ...]
    gain: np.ndarray
    update_gain: np.ndarray | None
    predicted_covariance: np.ndarray | None
    covariance: np.ndarray | None  # 估計值的誤差的共變異數
    residual: float | None  # 黎卡提方程式的殘差和各項大小的比值
    notes: tuple[str, ...]

    @property
    def current(self) -> bool:
        """估計值是否使用同一個取樣時刻的量測。"""
        return self.update_gain is not None

    @property
    def deviation(self) -> np.ndarray | None:
        """各狀態估計誤差的標準差，只有卡爾曼濾波才有。"""
        return None if self.covariance is None else np.sqrt(np.diag(self.covariance))

    @cached_property
    def filter(self) -> LinearSystem:
        """由 u 與 y 到狀態的估計值；輸入依序是受控體的全部輸入，再來是量測的輸出。"""
        c, d = self._outputs
        n, p = self.plant.order, len(c)
        m = np.zeros((n, p)) if self.update_gain is None else self.update_gain
        return self._system(
            self._error,
            np.hstack([self.plant.b - self.gain @ d, self.gain]),
            np.eye(n) - m @ c,
            np.hstack([-m @ d, m]),
        )

    @property
    def poles(self) -> np.ndarray:
        """估計誤差消失的快慢，和控制器的增益無關。"""
        return self.filter.poles

    @cached_property
    def error_decay(self) -> LinearSystem:
        """第 j 個輸入的脈衝響應，是一開始只有狀態 j 估計錯 1 時，各狀態之後的估計誤差。"""
        n, a = self.plant.order, self._error
        if self.plant.continuous:
            return self._system(a, np.eye(n), np.eye(n), np.zeros((n, n)))
        # 離散系統的脈衝在時刻 0 只經過 D，第 k 次是 C A^(k-1) B
        see = np.eye(n)
        if self.update_gain is not None:
            see = see - self.update_gain @ self._outputs[0]
        return self._system(a, a, see, see)

    def error_covariance(
        self, process_noise: Any, measurement_noise: Any, noise_input: Any = None
    ) -> np.ndarray:
        """這個估計器在指定的雜訊下，估計誤差的共變異數；引數和 ``kalman`` 相同。

        用來比較觀測器與卡爾曼濾波，或檢查實際的雜訊和設計時不同的影響。
        """
        root, r = _noise(
            self.plant, len(self.measured), process_noise, measurement_noise, noise_input
        )
        spread = root.T @ root + self.gain @ r @ self.gain.T
        predicted = _lyapunov(self._error, spread, self.plant.sample_time)
        return _frozen(_updated(predicted, self._outputs[0], self.update_gain, r))

    @property
    def _outputs(self) -> tuple[np.ndarray, np.ndarray]:
        rows = list(self.measured)
        return self.plant.c[rows], self.plant.d[rows]

    @property
    def _error(self) -> np.ndarray:
        """量測之前的估計誤差如何隨時間改變。"""
        return self.plant.a - self.gain @ self._outputs[0]

    def _system(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> LinearSystem:
        return LinearSystem(_frozen(a), _frozen(b), _frozen(c), _frozen(d), self.plant.sample_time)


@dataclass(frozen=True, eq=False)
class OutputFeedback:
    """以估計的狀態取代實際狀態的狀態回授，只需要量測的輸出。

    模型正確且一開始的估計值正確時，命令的響應和 ``feedback`` 的 ``closed_loop`` 完全相同，
    因此不另外列出；裕度與干擾的影響則不同。
    """

    feedback: StateFeedback
    estimator: Estimator

    @cached_property
    def controller(self) -> LinearSystem:
        """由命令 r 與量測 y 到控制器的輸出 u；輸入依序是全部的命令，再來是量測的輸出。

        狀態依序是估計的狀態（離散是量測之前的預測）與誤差的積分。
        """
        f, e = self.feedback, self.estimator
        plant, (c, d) = f.plant, e._outputs
        n, p = plant.order, len(c)
        summed = f.integral_gain is not None
        count = len(f.tracked) if summed else 0
        commands = len(f.tracked)
        step = plant.sample_time or 1.0
        m = np.zeros((n, p)) if e.update_gain is None else e.update_gain
        # u = from_state × 控制器的狀態 + direct × [命令, 量測]
        from_state = -f.gain @ (np.eye(n) - m @ c)
        command = np.zeros((plant.inputs, commands))
        if summed:
            from_state = np.hstack([from_state, f.integral_gain])
        elif f.reference_gain is not None:
            command = f.reference_gain
        direct = np.hstack([command, -f.gain @ m])
        a = scipy.linalg.block_diag(e._error, plant._origin * np.eye(count))
        b = np.zeros((n + count, commands + p))
        b[:n, commands:] = e.gain
        if summed:
            b[n:, :commands] = step * np.eye(count)
            for row, output in enumerate(f.tracked):
                b[n + row, commands + e.measured.index(output)] = -step
        enter = np.vstack([plant.b - e.gain @ d, np.zeros((count, plant.inputs))])
        return e._system(a + enter @ from_state, b + enter @ direct, from_state, direct)

    @cached_property
    def disturbance(self) -> LinearSystem:
        """命令是 0 時，由加在受控體輸入端的干擾到全部輸出。估計器不知道這個干擾。

        狀態依序是受控體的狀態、誤差的積分與估計的誤差。
        """
        f, e = self.feedback, self.estimator
        a, b, c, d = f._matrices
        k = f._whole_gain
        n = f.plant.order
        wrong = f.gain
        if e.update_gain is not None:
            wrong = f.gain @ (np.eye(n) - e.update_gain @ e._outputs[0])
        return e._system(
            np.block([[a - b @ k, b @ wrong], [np.zeros((n, len(a))), e._error]]),
            np.vstack([b, f.plant.b - e.gain @ e._outputs[1]]),
            np.hstack([c - d @ k, d @ wrong]),
            d,
        )

    @cached_property
    def open_loop(self) -> LinearSystem:
        """在受控體的輸入端切開的迴路，以負回授接回時就是閉迴路。"""
        plant, (c, d) = self.feedback.plant, self.estimator._outputs
        whole = self.controller
        first = whole.inputs - len(c)
        measured = self.estimator._system(plant.a, plant.b, c, d)
        back = self.estimator._system(whole.a, whole.b[:, first:], whole.c, whole.d[:, first:])
        return series(measured, back, -1.0)

    @property
    def poles(self) -> np.ndarray:
        """閉迴路的全部極點，也就是狀態回授的極點與估計器的極點。"""
        return self.disturbance.poles

    @cached_property
    def margins(self) -> Margins | None:
        """在受控體的輸入端的裕度。多個輸入時沒有單一的裕度，是 None。"""
        return margins(self.open_loop) if self.feedback.plant.inputs == 1 else None

    @cached_property
    def notes(self) -> tuple[str, ...]:
        notes = []
        try:
            found, alone = self.margins, self.feedback.margins
        except LinearSystemError as error:  # 階數較高且極點相差很多倍時
            found = alone = None
            notes.append(f"不能計算裕度：{error.reason}")
        if found is not None and abs(found.phase_margin) < _LOW_PHASE:
            text = f"相位裕度只有 {abs(found.phase_margin):.3g} 度"
            if alone is not None and abs(alone.phase_margin) >= _LOW_PHASE:
                text += f"，直接使用狀態時是 {abs(alone.phase_margin):.3g} 度"
            notes.append(text + "；延遲或模型的誤差容易使系統不穩定，須改變估計器或狀態回授的設計")
        if any(m.stability is Stability.UNSTABLE for m in self.controller.modes):
            notes.append(
                "控制器本身不穩定，只有接成閉迴路時才穩定；"
                "量測中斷或輸出飽和時，控制器的輸出可能持續變大"
            )
        return tuple(notes)


# --- 設計 ---


def place_observer(
    system: LinearSystem,
    poles: Iterable[complex],
    measured: int | Sequence[int] | None = None,
    current: bool | None = None,
) -> Estimator:
    """使估計誤差的極點位於指定的位置，個數等於狀態的個數。

    ``measured`` 是有量測的輸出編號，不填時是全部。``current`` 只用於離散系統，
    不填或 True 時以這一次的量測修正估計值，False 時只使用之前的量測。
    離散系統填 z 平面的位置，``z = exp(s × 取樣週期)``。
    """
    _check(system, "狀態估計")
    chosen = _outputs(system, measured, "量測的輸出")
    corrected = _corrected(system, current)
    found, c, _ = _seen(system, chosen)
    if found.unobservable:
        fix = "改用卡爾曼濾波，它不改變這些極點，或先移除相消的部分"
        if not found.detectable:
            fix = "增加量測，或改變量測的位置"
        raise LinearSystemError(
            f"由量測的輸出看不到極點 {_listed(found.unobservable)}，不能移到其他位置", fix=fix
        )
    wanted = _wanted(system, poles, system.order)
    a = system.a
    if (
        corrected
        and structure(
            LinearSystem(a, system.b, c @ a, system.d[list(chosen)], system.sample_time)
        ).unobservable
    ):
        raise LinearSystemError(
            "系統有位於 0 的極點（例如延遲），以這一次的量測修正時不能指定全部的極點",
            fix="改為不使用這一次的量測（current=False），或改用卡爾曼濾波",
        )
    if corrected:  # (I - M C) A 和 A (I - M C) 的極點相同，因此直接求 M
        update = _placed(a.T, (c @ a).T, wanted, system.sample_time, "量測", "卡爾曼濾波").T
        gain = a @ update
    else:
        update = None
        gain = _placed(a.T, c.T, wanted, system.sample_time, "量測", "卡爾曼濾波").T
    notes = []
    if len(chosen) > 1:
        notes.append("量測不只一個，符合這些極點的增益不只一組，這是對模型誤差較不敏感的一組")
    return _result(system, chosen, gain, update, notes)


def kalman(
    system: LinearSystem,
    process_noise: Any,
    measurement_noise: Any,
    measured: int | Sequence[int] | None = None,
    noise_input: Any = None,
    current: bool | None = None,
) -> Estimator:
    """使估計誤差的變異數最小的增益（穩態的卡爾曼濾波）。

    ``process_noise`` 是干擾的共變異數，``measurement_noise`` 是量測雜訊的共變異數，
    可以是矩陣、對角線的數字，或全部相同的一個數字；填入變異數，不是標準差。
    離散系統是每次取樣的變異數；連續系統是雙邊的功率頻譜密度（單位的平方乘上秒）。

    不填 ``noise_input`` 時干擾直接加在每個狀態的變化上；填入 G 時是 ``G w``，每個狀態一列、
    每個干擾一行，例如 ``system.b`` 表示干擾和輸入加在相同的位置。兩種雜訊須互相獨立且平均是 0。
    """
    _check(system, "狀態估計")
    chosen = _outputs(system, measured, "量測的輸出")
    corrected = _corrected(system, current)
    root, r = _noise(system, len(chosen), process_noise, measurement_noise, noise_input)
    found, c, _ = _seen(system, chosen)
    if not found.detectable:
        lost = [m for m in found.unobservable if m.stability is not Stability.STABLE]
        raise LinearSystemError(
            f"由量測的輸出看不到極點 {_listed(lost)}，它不會自行衰減，估計誤差不會消失",
            fix="增加量測，或改變量測的位置",
        )
    period = system.sample_time
    driven = structure(LinearSystem(system.a, root.T, c, np.zeros((len(c), len(root))), period))
    still = [m for m in driven.uncontrollable if m.stability is Stability.MARGINAL]
    if still:
        raise LinearSystemError(
            f"干擾不影響極點 {_listed(still)}，它也不會自行衰減，"
            "因此增益會逐漸變成 0，之後不再修正這個部分的誤差",
            fix="使干擾也加在對應的狀態，而且變異數大於 0，表示它可能改變",
        )
    transposed, covariance, residual = _riccati(system.a.T, c.T, root, r, period, "雜訊")
    update = None
    if corrected:
        update = np.linalg.solve(r + c @ covariance @ c.T, c @ covariance).T
    notes = []
    if found.unobservable:
        notes.append(
            f"由量測的輸出看不到極點 {_listed(found.unobservable)}，"
            "它們會自行衰減，這個部分的估計只依靠模型"
        )
    return _result(system, chosen, transposed.T, update, notes, covariance, r, residual)


def output_feedback(feedback: StateFeedback, estimator: Estimator) -> OutputFeedback:
    """把狀態回授和估計器組成只需要量測輸出的控制器，兩者須由相同的受控體設計。"""
    if not isinstance(feedback, StateFeedback) or not isinstance(estimator, Estimator):
        raise LinearSystemError(
            "須依序填入狀態回授與估計器",
            fix="先填入 lqr 或 place_poles 的結果，再填入 kalman 或 place_observer 的結果",
        )
    one, other = feedback.plant, estimator.plant
    same = one.sample_time == other.sample_time and all(
        np.array_equal(getattr(one, name), getattr(other, name)) for name in "abcd"
    )
    if not same:
        raise LinearSystemError(
            "狀態回授和估計器的受控體不同", fix="兩者都使用相同的系統，再選擇有量測的輸出"
        )
    if feedback.integral_gain is not None:
        missing = [i for i in feedback.tracked if i not in estimator.measured]
        if missing:
            raise LinearSystemError(
                f"第 {missing[0] + 1} 個輸出使用積分控制，卻沒有量測",
                fix="把它加入量測的輸出，或改用沒有積分的狀態回授",
            )
    if estimator.current and estimator._outputs[1].any():
        raise LinearSystemError(
            "輸入會立刻影響量測，而估計值又使用這一次的量測，控制器的輸出因此和自己有關",
            fix="設計估計器時，不使用這一次的量測（current=False）",
        )
    return OutputFeedback(feedback, estimator)


def sampled_noise(
    system: LinearSystem, density: Any, sample_time: Value, noise_input: Any = None
) -> np.ndarray:
    """連續的干擾經過一個取樣週期累積的共變異數，用在離散系統的 ``process_noise``。

    ``system`` 是連續系統，``density`` 是雙邊的功率頻譜密度，和連續系統的 ``process_noise`` 相同。
    結果已經包含 ``noise_input``，之後不必再填。取樣的感測器直接使用讀值的變異數，不必換算。
    """
    _check(system, "狀態估計")
    if not system.continuous:
        raise LinearSystemError(
            f"系統已經是離散的，取樣週期是 {system.sample_time:g} 秒", fix="填入連續系統"
        )
    period = _period(sample_time)
    if period is None:
        raise LinearSystemError("沒有填入取樣週期", fix="填入大於 0 的時間（秒）")
    root = _entering(system, density, noise_input)
    a, (scale, _) = scipy.linalg.matrix_balance(system.a, permute=False, separate=True)
    root = root / scale
    n = system.order
    size = float(np.linalg.norm(a)) * period
    halvings = max(0, math.ceil(math.log2(size / _SHORT))) if size > _SHORT else 0
    step = period / 2.0**halvings
    # 短時間的結果由矩陣指數得到，再以「前半段的影響延續到後半段」逐次加倍，每一項都不會是負值
    whole = scipy.linalg.expm(np.block([[-a, root.T @ root], [np.zeros((n, n)), a.T]]) * step)
    move = whole[n:, n:].T
    total = move @ whole[:n, n:]
    with np.errstate(all="ignore"):
        for _ in range(halvings):
            total = total + move @ total @ move.T
            move = move @ move
        total = (total + total.T) / 2 * scale[:, None] * scale
    if not np.isfinite(total).all():
        raise LinearSystemError(
            "一個取樣週期累積的變異數太大，超出可以表示的範圍", fix="縮短取樣週期，或檢查係數"
        )
    return _frozen(total)


# --- 計算 ---


def _corrected(system: LinearSystem, current: bool | None) -> bool:
    if current is None:
        return not system.continuous
    if not isinstance(current, bool):
        raise LinearSystemError(f"current 是 {current!r}", fix="填入 True、False，或不填")
    if current and system.continuous:
        raise LinearSystemError("連續系統沒有分成預測與修正", fix="不填 current")
    return current


def _seen(
    system: LinearSystem, chosen: tuple[int, ...]
) -> tuple[Structure, np.ndarray, np.ndarray]:
    c, d = system.c[list(chosen)], system.d[list(chosen)]
    return structure(LinearSystem(system.a, system.b, c, d, system.sample_time)), c, d


def _entering(system: LinearSystem, noise: Any, noise_input: Any) -> np.ndarray:
    """``F``，使 ``Fᵀ F`` 是干擾對各狀態的共變異數。"""
    n = system.order
    if noise_input is None:
        return _square_root(_weight("干擾的變異數 Q", noise, n, reason=_NOT_COVARIANCE))
    g = _numbers("noise_input", noise_input)
    if g.ndim == 1:
        g = g[:, None]
    if g.ndim != 2 or len(g) != n or not g.shape[1]:
        raise LinearSystemError(
            f"noise_input 的大小是 {'×'.join(map(str, g.shape)) or '一個數字'}，應有 {n} 列",
            fix="每個狀態一列、每個干擾一行，例如 system.b",
        )
    q = _weight("干擾的變異數 Q", noise, g.shape[1], reason=_NOT_COVARIANCE)
    return _square_root(q) @ g.T


def _noise(
    system: LinearSystem, count: int, process: Any, measurement: Any, noise_input: Any
) -> tuple[np.ndarray, np.ndarray]:
    root = _entering(system, process, noise_input)
    reason = "量測須有雜訊，變異數大於 0"
    return root, _weight("量測雜訊的變異數 R", measurement, count, True, reason)


def _updated(
    predicted: np.ndarray, c: np.ndarray, update: np.ndarray | None, r: np.ndarray
) -> np.ndarray:
    """修正之後的共變異數；這個形式對任何增益都成立，也不會因捨入誤差變成負值。"""
    if update is None:
        return predicted
    left = np.eye(len(predicted)) - update @ c
    return left @ predicted @ left.T + update @ r @ update.T


def _lyapunov(a: np.ndarray, spread: np.ndarray, period: float | None) -> np.ndarray:
    """誤差的穩態共變異數。"""
    a, (scale, _) = scipy.linalg.matrix_balance(a, permute=False, separate=True)
    q = spread / scale[:, None] / scale
    with np.errstate(all="ignore"):
        if period is None:
            p = scipy.linalg.solve_continuous_lyapunov(a, -q)
            terms = [a @ p, p @ a.T, q]
        else:
            p = scipy.linalg.solve_discrete_lyapunov(a, q)
            terms = [a @ p @ a.T, -p, q]
        size = sum(float(np.linalg.norm(t)) for t in terms)
        if not float(np.linalg.norm(sum(terms))) <= _RESIDUAL * size:
            raise LinearSystemError(
                "計算共變異數時受捨入誤差影響，沒有可靠的結果",
                fix="檢查係數、單位與雜訊是否相差太多倍；離散系統的取樣可能太快",
            )
    return (p + p.T) / 2 * scale[:, None] * scale


def _result(
    system: LinearSystem,
    chosen: tuple[int, ...],
    gain: np.ndarray,
    update: np.ndarray | None,
    notes: list[str],
    predicted: np.ndarray | None = None,
    r: np.ndarray | None = None,
    residual: float | None = None,
) -> Estimator:
    after = None
    if predicted is not None and r is not None:
        after = _frozen(_updated(predicted, system.c[list(chosen)], update, r))
    result = Estimator(
        system,
        chosen,
        _frozen(gain),
        None if update is None else _frozen(update),
        None if predicted is None else _frozen(predicted),
        after,
        residual,
        tuple(notes),
    )
    if not result.filter.stable:
        raise LinearSystemError(
            "求得的增益不能確定使估計誤差消失，受捨入誤差影響",
            fix="檢查係數與單位；離散系統的取樣可能太快",
        )
    return result
