"""即時執行時和裝置交換資料。時間由電腦的作業系統安排，屬於軟即時，不保證每次都準時。"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from labcontrol.core.signals import SignalKind
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import ChannelKind, Reading
from labcontrol.io.safety import SafeOutputs


class RealTime:
    """即時執行的設定，交給 ``Execution`` 的 ``realtime``。

    ``commands`` 是「輸出通道 → 訊號在 ``Plan.signals`` 中的位置」，每個週期算完後送出。
    ``on_reading`` 在每個週期計算之前收到讀取的輸入；省略時不讀取。兩者都在模擬的執行緒執行。
    沒有 ``outputs`` 時只依實際時間執行並量測，不使用裝置。

    連線與啟用輸出由呼叫者負責，這裡只會停用。``clock`` 與 ``sleep`` 供測試替換。
    """

    def __init__(
        self,
        outputs: SafeOutputs | None = None,
        commands: Mapping[str, int] | None = None,
        *,
        on_reading: Callable[[Reading], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._outputs = outputs
        self._commands = dict(commands or {})
        self._on_reading = on_reading
        self.clock = clock
        self.sleep = sleep
        if outputs is None and (self._commands or on_reading is not None):
            raise SimulationError("沒有指定裝置，不能讀寫", fix="填入 outputs")

    def check(self, simulation: Simulation) -> None:
        """確認這個模擬可以即時執行；開始之前就指出問題。"""
        if not simulation.fixed_step:
            raise SimulationError(
                "變步長求解器的計算時間不固定，不能即時執行", fix="求解器改用 rk4 或 euler"
            )
        if self._outputs is None:
            return
        limit = self._outputs.command_timeout
        if self._commands and 2 * simulation.step > limit:
            raise SimulationError(
                f"週期 {float(simulation.step):g} 秒太長，略過一次就會超過命令的時限 {limit:g} 秒",
                fix="縮短步長，或把 command_timeout 加長到週期的 2 倍以上",
            )
        channels = self._outputs.channels
        for name, index in self._commands.items():
            if name not in channels:
                raise SimulationError(
                    f"輸出通道「{name}」沒有設定限制", fix="在 limits 填入安全值與上下限"
                )
            signals = simulation.plan.signals
            if not 0 <= index < len(signals):
                raise SimulationError(
                    f"輸出通道「{name}」指定的訊號不存在", fix="使用 Plan.signals 中的位置"
                )
            signal = signals[index]
            digital = channels[name].kind is ChannelKind.DIGITAL
            wanted = SignalKind.BOOLEAN if digital else SignalKind.NUMBER
            if signal.shape != () or signal.port.kind is not wanted:
                raise SimulationError(
                    f"輸出通道「{name}」需要單一的{wanted.label}，"
                    f"「{signal.port.label}」不是",
                    fix=f"改用純量的{wanted.label}訊號",
                )

    # 以下由 Execution 在模擬的執行緒呼叫

    def read(self) -> None:
        if self._on_reading is not None:
            self._on_reading(self._outputs.read())

    def send(self, signals: tuple[Any, ...]) -> None:
        if self._commands:
            self._outputs.write({name: signals[i] for name, i in self._commands.items()})

    def disable(self, reason: str) -> None:
        """送出安全值並停用輸出；無法確認裝置收到時丟出 ``UnsafeStateError``。"""
        if self._outputs is not None:
            self._outputs.disable(reason)
