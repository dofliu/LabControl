"""把連續擷取的資料換成工作區的變數。"""

from __future__ import annotations

from labcontrol.analysis.workspace import Variable, usable_name
from labcontrol.core.units import Temperature, is_temperature
from labcontrol.io.acquisition import Samples


def acquired_variables(samples: Samples) -> tuple[Variable, ...]:
    """每個通道各成為一個時間序列，可以直接用於頻譜、濾波與擬合。

    名稱是「裝置_通道」。取樣率、實機驗證的情形與提早結束的原因寫在變數的說明。通道的單位是 K
    時視為溫度，不是溫差。
    """
    note = "；".join(
        (
            f"由「{samples.device}」擷取（{samples.verification}），取樣率 {samples.rate:.9g} Hz",
            *samples.notes,
        )
    )
    used: set[str] = set()
    found = []
    for channel in samples.channels:
        name = usable_name(f"{samples.device}_{channel.name}", used)
        used.add(name)
        unit = channel.unit
        kind = Temperature.ABSOLUTE if unit is not None and is_temperature(unit) else None
        found.append(
            Variable(name, samples.values[channel.name], unit, samples.time, kind, None, note)
        )
    return tuple(found)
