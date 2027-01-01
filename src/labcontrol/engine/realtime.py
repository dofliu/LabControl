"""即時執行時和裝置交換資料。時間由電腦的作業系統安排，屬於軟即時，不保證每次都準時。"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from labcontrol.blocks.hardware import HardwareBlock
from labcontrol.core.spec import SampleTime
from labcontrol.core.units import same_unit
from labcontrol.engine.compiler import Plan, common_divisor
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction
from labcontrol.io.safety import SafeOutputs
from labcontrol.io.safetygroup import SafeOutputGroup


@dataclass(frozen=True)
class Point:
    """模型中的一個硬體 I/O 模組。``signal`` 是它的輸出在 ``Plan.signals`` 中的位置。"""

    block_id: str
    name: str
    wanted: ChannelSpec
    time: SampleTime
    signal: int

    @property
    def reads(self) -> bool:
        return self.wanted.direction is Direction.INPUT


def points_of(plan: Plan) -> list[Point]:
    """模型中的硬體 I/O 模組，包含子系統內的。"""
    return [
        Point(s.block_id, s.block.name, s.block.channel, s.sample_time, s.outputs[0])
        for s in plan.steps
        if isinstance(s.block, HardwareBlock)
    ]


def mismatch(wanted: ChannelSpec, name: str, found: ChannelSpec | None) -> tuple[str, str] | None:
    """模型需要的通道不能使用裝置的通道 ``name`` 時，回傳原因與修正方式。"""
    fix = f"把「{wanted.name}」對應到裝置的{wanted.label}通道"
    if found is None:
        return f"裝置沒有通道「{name}」", fix
    if (found.kind, found.direction) != (wanted.kind, wanted.direction):
        return f"需要{wanted.label}，但裝置的通道「{name}」是{found.label}", fix
    if wanted.unit is not None and not same_unit(found.unit, wanted.unit):
        return (
            f"單位是 {wanted.unit}，但裝置的通道「{name}」是 {found.unit}",
            "改用單位相同的通道",
        )
    if wanted.kind is ChannelKind.COUNTER:
        if (found.minimum, found.maximum) != (wanted.minimum, wanted.maximum):
            return (
                f"計數的範圍是 {wanted.minimum} 到 {wanted.maximum}，但裝置的通道「{name}」是 "
                f"{found.minimum} 到 {found.maximum}，溢位後會得到錯誤的位移",
                "把計數輸入與編碼器換算的「計數的範圍」與「位元數」改成和裝置相同",
            )
        return None
    if wanted.minimum is not None and not (
        found.minimum <= wanted.minimum and wanted.maximum <= found.maximum
    ):
        unit = "" if wanted.unit == "1" else f" {wanted.unit}"
        return (
            (
                f"範圍 {wanted.minimum:g} 到 {wanted.maximum:g}{unit} 超出裝置通道「{name}」"
                f"的 {found.minimum:g} 到 {found.maximum:g}{unit}，結果會和模擬不同"
            ),
            "把模組的上下限改成裝置的範圍以內",
        )
    return None


class RealTime:
    """即時執行的設定，交給 ``Execution`` 的 ``realtime``。

    填入 ``outputs`` 時，模型中的硬體 I/O 模組和裝置交換資料；省略時使用模擬值，只依實際時間
    執行並量測。``wiring`` 是「模型的通道 → 裝置的通道」，沒有列出的使用相同的名稱；它屬於這台
    電腦的設定，不存在模型中。使用多個裝置時，``outputs`` 是 ``SafeOutputGroup``，裝置的通道寫成
    「裝置名稱/通道名稱」；讀寫都算在同一個週期內。

    ``exchange`` 是模組自行和外部交換資料的週期，例如由控制板計算的控制器；即時執行的週期會
    配合它。這類模組開始時要先確認外部的狀態，因此時刻 0 不列入工作時間與逾時。

    連線與啟用輸出由呼叫者負責，這裡只會停用。``clock`` 與 ``sleep`` 供測試替換。
    """

    def __init__(
        self,
        outputs: SafeOutputs | SafeOutputGroup | None = None,
        wiring: Mapping[str, str] | None = None,
        *,
        exchange: Fraction | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._outputs = outputs
        self._wiring = dict(wiring or {})
        self.exchange = exchange
        self.clock = clock
        self.sleep = sleep

    def inputs(self, plan: Plan) -> tuple[str, ...]:
        """模型要讀取的裝置通道，供 ``SafeOutputs.connect`` 使用。"""
        return tuple(dict.fromkeys(self._channel(p) for p in points_of(plan) if p.reads))

    def link(self, simulation: Simulation) -> Link:
        """檢查這個模擬能否即時執行，並把輸入模組改接到裝置；開始之前就指出問題。"""
        if not simulation.fixed_step:
            raise SimulationError(
                "變步長求解器的計算時間不固定，不能即時執行", fix="求解器改用 rk4 或 euler"
            )
        points = points_of(simulation.plan)
        # 所有交換資料的時刻都落在這個間隔的整數倍上；沒有交換資料時每一步都等待。
        times = [x for p in points for x in (p.time.period, p.time.offset)]
        if self.exchange is not None:
            times.append(self.exchange)
        period = common_divisor(*times) if times else simulation.step
        if period % simulation.step:
            raise SimulationError(
                f"交換資料的週期 {float(self.exchange):g} 秒不是步長 {simulation.step} 秒的整數倍",
                fix="調整步長，使它能整除週期",
            )
        if self._outputs is not None:
            self._check(points)
        return Link(simulation, self._outputs, points, self._channel, period)

    def _channel(self, point: Point) -> str:
        return self._wiring.get(point.wanted.name, point.wanted.name)

    def _check(self, points: list[Point]) -> None:
        if not points:
            raise SimulationError(
                "模型沒有硬體 I/O 模組，不會使用裝置", fix="加入硬體 I/O 模組，或改用模擬"
            )
        unknown = self._wiring.keys() - {p.wanted.name for p in points}
        if unknown:
            raise SimulationError(
                f"模型沒有使用通道「{'、'.join(sorted(unknown))}」",
                fix="在 wiring 使用模型中的通道名稱",
            )
        limit = self._outputs.command_timeout
        owners: dict[str, str] = {}
        for point in points:
            name = self._channel(point)
            self._check_channel(point, name)
            if point.reads:
                continue
            owner = owners.setdefault(name, point.name)
            if owner != point.name:
                raise SimulationError(
                    f"和模組「{owner}」使用裝置的同一個輸出通道「{name}」",
                    fix="在 wiring 改用不同的通道",
                    block=point.name,
                )
            if 2 * point.time.period > limit:
                raise SimulationError(
                    f"取樣週期 {float(point.time.period):g} 秒太長，"
                    f"略過一次就會超過命令的時限 {limit:g} 秒",
                    fix="縮短取樣週期，或把 command_timeout 加長到週期的 2 倍以上",
                    block=point.name,
                )

    def _check_channel(self, point: Point, name: str) -> None:
        problem = mismatch(point.wanted, name, self._outputs.available.get(name))
        if problem is None and not point.reads and name not in self._outputs.channels:
            problem = f"裝置的輸出通道「{name}」沒有設定限制", "在 limits 填入安全值與上下限"
        if problem is not None:
            raise SimulationError(problem[0], fix=problem[1], block=point.name)


class Link:
    """一次即時執行和裝置的連接，由 ``Execution`` 在模擬的執行緒使用。

    ``count`` 是主要時間步數。只在各模組的取樣時刻讀寫；時刻 0 所有模組都會計算，因此讀取全部
    的輸入，但輸出仍等到自己的取樣時刻才送出。
    """

    def __init__(
        self,
        simulation: Simulation,
        outputs: SafeOutputs | SafeOutputGroup | None,
        points: list[Point],
        channel: Callable[[Point], str],
        period: Fraction,
    ) -> None:
        self.period = float(period)
        self._cycle = int(period / simulation.step)
        self._outputs = outputs
        self._readers: list[tuple[int, int, str, Callable[[Any], None]]] = []
        self._writers: list[tuple[int, int, str, int]] = []
        if outputs is None:
            return
        for point in points:
            rate = (int(x / simulation.step) for x in (point.time.period, point.time.offset))
            if point.reads:
                supply = simulation.supply(point.block_id, "u")
                self._readers.append((*rate, channel(point), supply))
            else:
                self._writers.append((*rate, channel(point), point.signal))

    def begins_cycle(self, count: int) -> bool:
        return count % self._cycle == 0

    def read(self, count: int) -> None:
        due = [
            (name, supply)
            for period, offset, name, supply in self._readers
            if count == 0 or count % period == offset
        ]
        if due:
            values = self._outputs.read(*(name for name, _ in due)).values
            for name, supply in due:
                supply(values[name])

    def send(self, count: int, signals: tuple[Any, ...]) -> None:
        commands = {
            name: signals[index]
            for period, offset, name, index in self._writers
            if count % period == offset
        }
        if commands:
            self._outputs.write(commands)

    def disable(self, reason: str) -> None:
        """送出安全值並停用輸出；無法確認裝置收到時丟出 ``UnsafeStateError``。"""
        if self._outputs is not None:
            self._outputs.disable(reason)
