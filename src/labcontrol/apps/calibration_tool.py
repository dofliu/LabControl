"""校正的操作：讀取通道目前的值，以及把使用者填寫的文字換成校正。不含畫面。"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from labcontrol.apps.paramtext import normalized, parse_number
from labcontrol.core.errors import LabControlError
from labcontrol.io.calibration import Calibration, CalibrationError, Method, calibrate
from labcontrol.io.device import ChannelError, ChannelKind, ChannelSpec, Device, Direction

SAMPLES = 20
INTERVAL = 0.005
"""連續讀取的次數與間隔（秒）：全程約 0.1 秒，用來減少雜訊。"""


@dataclass(frozen=True)
class Measured:
    """連續讀取的結果，使用通道的單位。``clipped`` 是有讀值停在通道範圍的端點。"""

    mean: float
    deviation: float
    count: int
    clipped: bool


def measurable(channel: ChannelSpec) -> bool:
    """可以套用校正的通道。"""
    return channel.kind in (ChannelKind.ANALOG, ChannelKind.PWM)


def measure(
    device: Device,
    name: str,
    *,
    cancelled: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], None] = time.sleep,
) -> Measured | None:
    """連線後讀取一個輸入通道，再關閉連線；``cancelled`` 成立時提早結束並傳回 None。

    只選用這個輸入，因此裝置沒有可以寫入的通道，不會輸出。
    """
    channel = next((c for c in device.channels if c.name == name), None)
    if channel is None or channel.direction is not Direction.INPUT or not measurable(channel):
        raise ChannelError(
            "不是類比輸入，不能讀取", fix="選擇類比輸入通道", device=device.name, channel=name
        )
    values: list[float] = []
    with device.connect(name):
        while len(values) < SAMPLES:
            if cancelled():
                return None
            if values:
                sleep(INTERVAL)
            values.append(device.read(name).values[name])
    return Measured(
        statistics.fmean(values),
        statistics.stdev(values),
        len(values),
        any(not channel.minimum < value < channel.maximum for value in values),
    )


def build(
    method: Method,
    points: Sequence[tuple[str, str]],
    *,
    raw_unit: str,
    unit: str,
    day: str,
    basis: str,
    usable: tuple[str, str] = ("", ""),
) -> Calibration:
    """由填寫的文字建立校正；不合規定時丟出說明原因的錯誤。

    整列都空白的校正點略過。``usable`` 是可以使用的原始值的範圍，空白的一端使用校正點的範圍。
    """
    raw, reference = [], []
    for number, pair in enumerate(points, 1):
        texts = [normalized(text) for text in pair]
        if not any(texts):
            continue
        for text, what in zip(texts, ("原始值", "參考值"), strict=True):
            if not text:
                raise CalibrationError(f"第 {number} 點沒有{what}", fix=f"填入{what}，或刪除這一點")
        raw.append(parse_number(texts[0], f"第 {number} 點的原始值"))
        reference.append(parse_number(texts[1], f"第 {number} 點的參考值"))
    if not raw:
        raise CalibrationError("還沒有校正點", fix="在已知的物理量下記錄原始值，並填入參考值")
    try:
        when = date.fromisoformat(normalized(day))
    except ValueError:
        reason = f"日期「{day}」不合規定" if day.strip() else "沒有填入校正的日期"
        raise CalibrationError(reason, fix="填入年-月-日，例如 2027-01-31") from None
    ends = [parse_number(text, "可以使用的範圍") if normalized(text) else None for text in usable]
    limits = None
    if ends != [None, None]:
        limits = (
            min(raw) if ends[0] is None else ends[0],
            max(raw) if ends[1] is None else ends[1],
        )
    return calibrate(
        method,
        raw,
        reference,
        raw_unit=raw_unit,
        unit=normalized(unit) or "1",
        day=when,
        basis=basis,
        usable=limits,
    )


def residuals(
    calibration: Calibration, points: Sequence[tuple[str, str]]
) -> tuple[float | None, ...]:
    """每一列的殘差（SI）；空白的列，以及沒有殘差可言的方法，都是 None。"""
    if calibration.method is not Method.LINEAR:
        return (None,) * len(points)
    found = iter(calibration.residuals)
    return tuple(next(found) if any(normalized(t) for t in pair) else None for pair in points)


def describe_measured(
    measured: Measured, channel: ChannelSpec, calibration: Calibration | None
) -> str:
    """讀取的結果；已有可以使用的校正時，也列出換算後的值，供操作者用另外的點檢查。"""
    unit = _suffix(channel.unit)
    text = (
        f"讀取 {measured.count} 次：平均 {measured.mean:.6g}{unit}，"
        f"標準差 {measured.deviation:.3g}{unit}。"
    )
    if calibration is not None:
        try:
            value = calibration.to_value(measured.mean)
        except LabControlError:
            text += "以加入這一點之前的校正不能換算，因為超出範圍。"
        else:
            text += f"以加入這一點之前的校正換算是 {value:.6g}{_suffix(calibration.unit)}。"
    if measured.clipped:
        text += "有讀值停在通道範圍的端點，實際的值可能在範圍之外，不適合作為校正點。"
    return text


def convertible(channel: ChannelSpec, calibration: Calibration, value: float) -> str:
    """模擬的讀值不能換算時的原因；可以換算時是空的。"""
    if not math.isfinite(value):
        return ""  # 由裝置說明
    try:
        calibration.to_value(min(max(value, channel.minimum), channel.maximum))
    except CalibrationError as error:
        return error.reason
    return ""


def _suffix(unit: str | None) -> str:
    return "" if unit in (None, "1") else f" {unit}"
