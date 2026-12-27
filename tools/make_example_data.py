"""產生 ``examples/data`` 的示範資料。

資料全部由下列公式與固定的亂數計算產生，不是實測資料。公式中的數值就是正確答案，
``tests/test_workbench_examples.py`` 以它們驗收匯入到繪圖的流程。

用法：python tools/make_example_data.py [輸出的資料夾]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "data"
_WARNING = "計算產生的示範資料，不是實測資料"

# 振動：頻率 (Hz)、振幅 (m/s²)、相位 (度)，以 A cos(2πft + φ) 表示。
TONES = ((29.3, 2.0, 30.0), (58.6, 0.6, -45.0), (137.2, 0.3, 100.0))
RATE = 1000  # 每秒取樣次數
DRIFT = (0.3, 1.5)  # 感測器的緩慢漂移：頻率與振幅
STARTUP = (8.0, 0.12, 17.0)  # 啟動時的暫態：振幅、時間常數 (s)、頻率
VIBRATION_NOISE = 0.2  # m/s²

# 壓力感測器：壓力 (kPa) = SPAN × 電壓 (V) + OFFSET。
SPAN, OFFSET = 125.0, -62.5
SENSOR_NOISE = 0.002  # V
# 充氣：壓力 = FINAL (1 − exp(−t / TAU))，超出校正的範圍前就停止上升。
FINAL, TAU = 400.0, 12.0
MISSING = (87, 88, 301)  # 沒有收到資料的筆（由 0 起算）


def vibration() -> str:
    # RandomState 的數列固定，不會隨 NumPy 的版本改變。
    noise = np.random.RandomState(12).normal(0, VIBRATION_NOISE, 6 * RATE)
    t = np.arange(6 * RATE) / RATE
    size, tau, frequency = STARTUP
    a = size * np.exp(-t / tau) * np.sin(2 * np.pi * frequency * t)
    a += DRIFT[1] * np.sin(2 * np.pi * DRIFT[0] * t) + noise
    for f, amplitude, phase in TONES:
        a += amplitude * np.cos(2 * np.pi * f * t + np.radians(phase))
    lines = [f"{i * 1000 // RATE},{value:.4f}" for i, value in enumerate(a)]
    return _table("時間 (ms),加速度 (m/s²)", lines)


def calibration() -> str:
    """壓力由 0 升到 500 kPa 再降回 0，每 50 kPa 一點。"""
    rising = np.arange(0, 501, 50)
    pressure = np.concatenate([rising, rising[::-1]])
    noise = np.random.RandomState(34).normal(0, SENSOR_NOISE, len(pressure))
    voltage = (pressure - OFFSET) / SPAN + noise
    return _table(
        "標準壓力 (kPa),校正電壓 (V)",
        [f"{p},{v:.4f}" for p, v in zip(pressure, voltage, strict=True)],
    )


def filling() -> str:
    t = np.arange(601) / 10
    pressure = FINAL * (1 - np.exp(-t / TAU))
    noise = np.random.RandomState(56).normal(0, SENSOR_NOISE, len(t))
    voltage = (pressure - OFFSET) / SPAN + noise
    return _table(
        "時間 (s),電壓 (V)",
        [
            f"{at:.1f},{'' if i in MISSING else f'{v:.4f}'}"
            for i, (at, v) in enumerate(zip(t, voltage, strict=True))
        ],
    )


FILES = {
    "vibration.csv": vibration,
    "pressure_calibration.csv": calibration,
    "pressure_filling.csv": filling,
}


def _table(titles: str, lines: list[str]) -> str:
    return "\n".join([_WARNING, titles, *lines, ""])


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, make in FILES.items():
        # 加上 BOM，在 Excel 中開啟時中文才會正確。
        (folder / name).write_text(make(), encoding="utf-8-sig", newline="\n")
        print(folder / name)


if __name__ == "__main__":
    main()
