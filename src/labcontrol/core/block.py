"""模組基底類別：由規格建立模組，並定義引擎呼叫的執行方法。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from labcontrol.core.signals import Shape, SignalError, describe_shape
from labcontrol.core.signalunits import SignalUnit
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    PortSpec,
    SampleTime,
    SpecError,
    check_ports,
)

Signals = Sequence[Any]
Units = Mapping[str, SignalUnit | None]  # 埠或參數的名稱 → 單位；None 表示不知道


def _empty() -> np.ndarray:
    return np.zeros(0)


@dataclass(frozen=True)
class BlockState:
    """初始狀態。兩種狀態都存成一維 ``float64`` 陣列；布林以 0 與 1 表示。"""

    continuous: np.ndarray = field(default_factory=_empty)
    discrete: np.ndarray = field(default_factory=_empty)

    def __post_init__(self) -> None:
        for name in ("continuous", "discrete"):
            # 一律複製，避免執行時改到參數或其他模組的資料。
            value = np.array(getattr(self, name), dtype=np.float64)
            if value.ndim != 1 or not np.all(np.isfinite(value)):
                raise SpecError("初始狀態不合規定", fix="使用一維且數值有限的陣列")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class InitContext:
    """編譯後才知道的資訊。``period`` 只有離散執行時才有值。"""

    input_shapes: tuple[Shape, ...]
    period: Fraction | None = None


@dataclass(frozen=True)
class Recording:
    """要求引擎記錄這個模組的所有輸入，每 ``every`` 個取樣時刻一筆。

    超過 ``limit`` 筆時，``keep`` 決定保留最新（``latest``）或最早（``first``）的資料。
    ``variable`` 是工作區的變數名稱，同一模型中不可重複。
    """

    limit: int
    keep: str = "latest"
    every: int = 1
    variable: str | None = None

    def __post_init__(self) -> None:
        if self.limit < 1 or self.every < 1 or self.keep not in ("latest", "first"):
            raise SpecError(
                f"記錄設定不合規定（{self}）",
                fix="limit 與 every 至少為 1，keep 用 latest 或 first",
            )


@dataclass(frozen=True)
class OutputGroup:
    """在同一時刻受相同輸入影響的輸出，一起計算。內容是埠的位置。"""

    outputs: tuple[int, ...]
    inputs: tuple[int, ...]


class Block:
    """所有模組的基底。子類別提供 ``spec``，並覆寫需要的方法。

    執行方法的 ``u`` 與回傳的輸出都依埠的順序排列。``outputs`` 收到的 ``u`` 中，
    非直接饋通的輸入是 None，因為當下還沒有算出它的值；覆寫 ``define_dependencies`` 時，
    還沒有算出的其他輸入也是 None。

    ``outputs``、``derivatives``、``zero_crossings`` 會被求解器重複呼叫，不可改變狀態、
    不可修改傳入的陣列，也不可有其他副作用。
    """

    spec: ClassVar[BlockSpec]
    # 輸出是同一個物體的不同讀值（例如速度與位置）時設為 True：使用了其中一個，就不提醒其他的沒有使用。
    outputs_are_readings: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "spec" in cls.__dict__ and not isinstance(cls.spec, BlockSpec):
            raise SpecError(
                f"類別 {cls.__name__} 的 spec 不是 BlockSpec", fix="改用 BlockSpec 建立"
            )

    def __init__(self, name: str, params: Mapping[str, Any] | None = None) -> None:
        if not isinstance(getattr(self, "spec", None), BlockSpec):
            raise SpecError(f"類別 {type(self).__name__} 沒有規格", fix="在類別中定義 spec")
        self.name = name
        values = {p.name: p.default for p in self.spec.params}
        values.update(self._check_params(params or {}))
        self.params: Mapping[str, Any] = MappingProxyType(values)
        self.prepare()
        self.input_ports, self.output_ports, self.sample_time, self.output_groups = (
            self._structure()
        )

    # --- 由參數決定的結構，預設與 spec 相同 ---

    def port_mark(self, port: str) -> str:
        """方塊圖上寫在埠旁邊的符號，例如加減的正負號；空字串表示寫埠的顯示名稱。"""
        return ""

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return self.spec.inputs

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return self.spec.outputs

    def define_sample_time(self) -> SampleTime:
        return self.spec.sample_time

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        """每個輸出在同一時刻受哪些輸入影響（輸出埠 → 輸入埠），沒有時填空的 tuple。

        None 表示全部的輸出都受每個直接饋通的輸入影響。各輸出使用不同的輸入時才需要覆寫，例如
        齒輪的轉速往前傳、力矩往回傳；否則把兩個方向都接上時，會被當成代數迴路。

        覆寫後，``outputs`` 在同一時刻會分幾次呼叫，每次只提供其中一組輸出需要的輸入，其他是
        None。回傳的個數不變，不能計算的輸出填 None；引擎只取用當次那一組的輸出。
        """
        return None

    def define_recording(self) -> Recording | None:
        """需要引擎記錄輸入時回傳設定；所有輸入都必須是必接。預設不記錄。"""
        return None

    def custom_code(self) -> str | None:
        """模擬時會執行使用者撰寫的程式碼時，回傳它的全文；使用者同意後模型才能執行。

        這種模組只能在 ``initialize`` 之後執行程式碼。建立模組、檢查與開啟檔案時都還沒有
        取得同意，因此其他方法不可執行。
        """
        return None

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        """由輸入維度決定輸出維度。跟隨輸入的輸出採逐元素運算規則：純量可配合任何維度。"""
        follow: Shape = ()
        for port, shape in zip(self.input_ports, input_shapes, strict=True):
            if port.shape is not None or shape == ():
                continue
            if follow not in ((), shape):
                raise SignalError(
                    f"輸入是{describe_shape(shape)}，與其他輸入的{describe_shape(follow)}不同",
                    fix="讓各輸入的維度相同，或改用純量",
                    block=self.name,
                    port=port.name,
                )
            follow = shape
        return tuple(follow if p.shape is None else p.shape for p in self.output_ports)

    def infer_units(self, u: Units, p: Units) -> Units:
        """由輸入 ``u`` 與參數 ``p`` 的單位推導輸出的單位，規則見 ``core/signalunits.py``。

        沒有列出的輸出與 None 都表示不知道；規格已指定單位的輸出不必列出。應該相同的單位以
        ``agree`` 或 ``total`` 合併，不符時會丟出錯誤，檢查模型時列為警告。
        推導時會反覆呼叫：輸入由不知道變成知道時，已經回傳的單位不可再改變。
        """
        return {}

    # --- 開啟舊檔 ---

    @classmethod
    def upgrade_params(cls, params: Mapping[str, Any], version: int) -> Mapping[str, Any]:
        """把第 ``version`` 版規格存下的參數換成目前版本；提高 ``spec.version`` 時必須覆寫。

        收到的是使用者輸入的原值，可能帶有單位（``Quantity``）。不可修改 ``params``，須回傳新的。
        """
        raise SpecError(
            f"無法由第 {version} 版的參數換成第 {cls.spec.version} 版",
            fix=f"在類別 {cls.__name__} 實作 upgrade_params",
        )

    # --- 執行方法 ---

    def prepare(self) -> None:
        """由參數計算係數並檢查參數組合。建立時與每次調整參數後呼叫，不可更動狀態。"""

    def initialize(self, context: InitContext) -> BlockState:
        """每次開始模擬時呼叫，回傳初始狀態。"""
        return BlockState()

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        if self.output_ports:
            raise self._not_implemented("outputs", "有輸出埠")
        return ()

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if xc.size:
            raise self._not_implemented("derivatives", "有連續狀態")
        return xc

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """在每個取樣時刻呼叫一次，回傳新的離散狀態；不可就地修改 ``xd``。

        連續模組也可以有離散狀態（例如記住前一次的輸入），每個主要時間步都算取樣時刻。
        """
        if xd.size:
            raise self._not_implemented("update", "有離散狀態")
        return xd

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """回傳重設後的連續狀態，供彈跳、外部重設等狀態跳變使用；預設不變。

        每個主要時間步與 ``update`` 同時呼叫一次，兩者收到的都是更新前的狀態。
        不可就地修改 ``xc``。
        """
        return xc

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """回傳一維陣列；任何一個值變號時，變步長求解器會停在變號的時刻。

        停下的時刻是主要時間步，會呼叫 ``update`` 與 ``reset``；此時的值已經變號或剛好為 0，
        不會停在變號之前，因此值為 0 時須當成已經變號。個數只能在調整參數後改變，例如沒有摩擦時
        回傳空的陣列，省去檢查的時間。以離散方式執行與定步長求解時不使用。
        """
        return _empty()

    def next_jump(self, t: float) -> float:
        """回傳 ``t`` 之後（不含 ``t``）輸出或斜率下一次跳變的時刻；沒有時回傳無限大。

        給跳變時刻只由時間與參數決定的模組使用，例如方波。變步長求解器會剛好停在該時刻，
        不必像 ``zero_crossings`` 先跨過再往回找，因此較快也較準確。
        在跳變的時刻，``outputs`` 須回傳跳變後的值。以離散方式執行與定步長求解時不使用。
        """
        return math.inf

    def fixed_states(self, size: int) -> np.ndarray:
        """離散狀態中，哪些是記號（例如自動或手動、已有的筆數），不是可以連續改變的數值。

        回傳長度 ``size`` 的布林陣列，預設都不是。線性化與尋找平衡點時不改變記號。
        以連續方式執行的模組，離散狀態一律視為記號，不必覆寫。
        """
        return np.zeros(size, dtype=bool)

    def terminate(self) -> None:
        """釋放資源；發生例外時也會呼叫。"""

    # --- 執行中調整參數 ---

    def tune(self, changes: Mapping[str, Any]) -> None:
        """一次套用多個參數；任何一個不合格就全部不套用。由引擎在主要時間步之間呼叫。"""
        checked = self._check_params(changes)
        fixed = [p.label for p in self.spec.params if p.name in checked and not p.tunable]
        if fixed:
            raise ParameterError(
                f"參數「{'、'.join(fixed)}」不能在執行中調整",
                fix="停止模擬後再修改",
                block=self.name,
            )
        previous = self.params
        self.params = MappingProxyType({**previous, **checked})
        try:
            self.prepare()
            if self._structure() != (
                self.input_ports,
                self.output_ports,
                self.sample_time,
                self.output_groups,
            ):
                raise ParameterError(
                    "這次調整會改變埠、直接饋通或取樣時間",
                    fix="停止模擬後再修改",
                    block=self.name,
                )
        except Exception:
            self.params = previous
            self.prepare()
            raise

    # --- 內部 ---

    def _structure(
        self,
    ) -> tuple[tuple[PortSpec, ...], tuple[PortSpec, ...], SampleTime, tuple[OutputGroup, ...]]:
        inputs, outputs = tuple(self.define_inputs()), tuple(self.define_outputs())
        check_ports(inputs, outputs, self.name)
        sample_time = self.define_sample_time()
        if sample_time.mode == "constant" and inputs:
            raise SpecError(
                "取樣時間是常值，但有輸入埠",
                fix="改用繼承，常值只給沒有輸入的模組使用",
                block=self.name,
            )
        return inputs, outputs, sample_time, self._group_outputs(inputs, outputs)

    def _group_outputs(
        self, inputs: tuple[PortSpec, ...], outputs: tuple[PortSpec, ...]
    ) -> tuple[OutputGroup, ...]:
        """依 ``define_dependencies`` 分組，順序依各組的第一個輸出。"""
        direct = tuple(i for i, port in enumerate(inputs) if port.feedthrough)
        declared = self.define_dependencies()
        if declared is None or not (outputs or declared):  # 沒有輸出的模組也要排入順序
            return (OutputGroup(tuple(range(len(outputs))), direct),)

        def wrong(reason: str, fix: str) -> SpecError:
            return SpecError(f"define_dependencies {reason}", fix=fix, block=self.name)

        names = [port.name for port in outputs]
        if set(declared) != set(names):
            raise wrong(
                f"列出的輸出是「{'、'.join(declared)}」，和輸出埠「{'、'.join(names)}」不同",
                "每個輸出埠列出一次",
            )
        position = {inputs[i].name: i for i in direct}
        groups: dict[tuple[int, ...], list[int]] = {}
        for k, name in enumerate(names):
            if isinstance(declared[name], str):
                raise wrong(f"的「{name}」是文字", "改用 tuple 列出輸入埠，例如 ('u',)")
            if unknown := [x for x in declared[name] if x not in position]:
                raise wrong(
                    f"的「{name}」列出「{'、'.join(unknown)}」，不是直接饋通的輸入埠",
                    "只列出這個模組中 feedthrough 為 True 的輸入埠",
                )
            groups.setdefault(tuple(sorted({position[x] for x in declared[name]})), []).append(k)
        if unused := set(direct).difference(*groups):
            listed = "、".join(inputs[i].name for i in sorted(unused))
            raise wrong(
                f"沒有任何輸出使用輸入「{listed}」", "把這個輸入埠的 feedthrough 改成 False"
            )
        return tuple(OutputGroup(tuple(found), used) for used, found in groups.items())

    def _check_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        specs = {p.name: p for p in self.spec.params}
        unknown = [str(name) for name in params if name not in specs]
        if unknown:
            raise ParameterError(
                f"沒有參數「{'、'.join(unknown)}」",
                fix=f"可用的參數：{'、'.join(specs) or '（無）'}",
                block=self.name,
            )
        return {name: specs[name].check(value, self.name) for name, value in params.items()}

    def _not_implemented(self, method: str, why: str) -> SpecError:
        return SpecError(
            f"{why}，但沒有實作 {method}",
            fix=f"在類別 {type(self).__name__} 實作 {method}",
            block=self.name,
        )
