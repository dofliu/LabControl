"""可以重現的亂數與雜訊的共同參數，供訊號源與感測元件使用。"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from labcontrol.core.block import Units
from labcontrol.core.signalunits import Known, SignalUnit, difference, multiply, named
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Temperature

_CHUNK = 256  # 一次產生的個數，須是 4 的倍數（Philox 每次產生 4 個整數）
_HERTZ = SignalUnit("Hz")


def noise_params(std: float) -> tuple[ParamSpec, ...]:
    """雜訊的大小與種子；``std`` 是標準差的預設值。"""
    return (
        ParamSpec(
            "noise",
            "雜訊的定義",
            "std",
            ParamKind.CHOICE,
            choices={"std": "每次取樣的標準差", "density": "密度（每 √Hz）"},
        ),
        ParamSpec(
            "std",
            "標準差",
            std,
            minimum=0.0,
            tunable=True,
            description="以標準差定義時使用；改變取樣週期時，每一筆的大小不變",
            temperature=Temperature.DIFFERENCE,
        ),
        ParamSpec(
            "density",
            "雜訊密度",
            0.0,
            minimum=0.0,
            tunable=True,
            description="以密度定義時使用，單邊，例如 20 uV/Hz**0.5；標準差是密度除以 √(2 × 取樣週期)",
            temperature=Temperature.DIFFERENCE,
        ),
        ParamSpec(
            "seed",
            "種子",
            0,
            ParamKind.INTEGER,
            minimum=0,
            description="種子與模組名稱都相同時，每次得到相同的雜訊；換一個數字得到另一組",
        ),
    )


def noise_size(params: Mapping[str, Any]) -> float:
    """每一筆的標準差。"""
    if params["noise"] == "std":
        return float(params["std"])
    return float(params["density"] / math.sqrt(2 * params["period"]))


def noise_unit(params: Mapping[str, Any], p: Units) -> Known:
    """雜訊的單位；是溫度時一定是溫差。"""
    if params["noise"] == "std":
        return p["std"]
    product = multiply((p["density"], 1), (_HERTZ, 0.5))
    return difference(named(product, "雜訊密度乘上頻率的平方根"))


class NoiseSequence:
    """平均 0、標準差 1 且互相獨立的數列，第 ``k`` 個數值只由名稱、種子與 ``k`` 決定。

    因此同一個時刻重複計算時結果相同，也不需要把產生器的狀態存在模組的狀態中。名稱不同的模組
    使用不同的數列，種子都是預設值時，兩個感測器的雜訊才不會完全相同。

    只使用 NumPy 保證不會改變的原始整數，再自行換成分布；``Generator.normal`` 等方法的結果
    可能隨 NumPy 的版本改變。
    """

    def __init__(self, name: str, seed: int, uniform: bool = False) -> None:
        digest = hashlib.sha256(f"{seed}\n{name}".encode()).digest()
        self._key = int.from_bytes(digest[:16], "little")
        self._uniform = uniform
        self._number = -1
        self._values = np.empty(0)

    def __getitem__(self, k: int) -> float:
        number, place = divmod(k, _CHUNK)
        if number != self._number:
            self._values, self._number = self._chunk(number), number
        return float(self._values[place])

    def _chunk(self, number: int) -> np.ndarray:
        raw = np.random.Philox(key=self._key, counter=number * _CHUNK).random_raw(_CHUNK)
        # 52 位元的小數，取每一格的中央；加上 0.5 後仍可準確表示，因此不會是 0 或 1。
        fraction = ((raw >> np.uint64(12)) + 0.5) * 2.0**-52
        if self._uniform:
            return math.sqrt(12) * (fraction - 0.5)
        from scipy.special import ndtri  # 常態分布累積機率的反函數

        return np.asarray(ndtri(fraction))


def sample_number(t: float, period: float, offset: float) -> int:
    """時刻 ``t`` 是第幾次取樣，由 1 開始；第一次取樣之前（只在時刻 0 計算一次）是 0。"""
    return 0 if t < offset else 1 + round((t - offset) / period)
