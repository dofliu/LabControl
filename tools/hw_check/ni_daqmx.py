"""在安裝 NI 原廠驅動的電腦確認 NI-DAQmx 驅動：查詢、逐點讀取、連續擷取、占用與遺失。

只讀取，不輸出，也不需要接線。可以使用 NI MAX 建立的模擬裝置，程序見 docs/hw_tests/NI.md。

    python tools/hw_check/ni_daqmx.py --device Dev1
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from hw_common import RESULTS, Ask, Report, Stopped, ask_details, attempt, finish, run_program

from labcontrol.io.acquisition import Acquisition
from labcontrol.io.device import ChannelKind, Device, DeviceError, Direction, SampleLossError
from labcontrol.io.deviceconfig import DeviceConfig, create_device
from labcontrol.io.drivers import Driver, load_drivers

DRIVER = "labcontrol.nidaqmx"
READS = 50
RATE, COUNT = 1000.0, 3000
CHANNELS = 2  # 最多使用幾個類比通道
SLACK = 1.0  # 開始、取回與停止另外需要的秒數
OVERDUE = 2.0  # 停止取回的時間是緩衝區的幾倍


class Steps:
    def __init__(self, device: Device, other: Device, buffer_seconds: float) -> None:
        self.report = Report()
        self._device, self._other, self._buffer = device, other, buffer_seconds
        self._inputs = [c for c in device.channels if c.direction is Direction.INPUT]
        self._names = [c.name for c in self._inputs if c.kind is ChannelKind.ANALOG][:CHANNELS]
        if not self._names:
            raise Stopped("這個裝置沒有可以測試的類比輸入")
        self._clock = device.acquisition is not None
        self.expected = 6 if self._clock else 3

    def run(self) -> None:
        self._channels()
        with self._device.connect(*self._names):
            self._read("逐點讀取")
            self._busy()
            if self._clock:
                rate = min(RATE, self._device.acquisition.highest_rate(len(self._names)))
                rate = max(rate, self._device.acquisition.minimum_rate)
                self._acquire(rate)
                self._read("擷取之後逐點讀取")
                self._overflow(rate)
            else:
                print("這個裝置不能連續擷取，略過相關的項目")

    def _channels(self) -> None:
        kinds = {
            kind.label: sum(c.kind is kind for c in self._inputs)
            for kind in (ChannelKind.ANALOG, ChannelKind.DIGITAL)
        }
        channel = next(c for c in self._device.channels if c.name == self._names[0])
        able = self._device.acquisition
        rates = (
            {}
            if able is None
            else {
                "minimum_rate": able.minimum_rate,
                "maximum_rate": able.maximum_rate,
                "total_rate": able.total_rate,
            }
        )
        self.report.add(
            "向驅動查詢通道",
            True,
            "、".join(f"{label} {count} 個" for label, count in kinds.items())
            + f"，範圍 {channel.minimum:g} 到 {channel.maximum:g} V；請和 NI MAX 核對",
            counts=kinds,
            range=[channel.minimum, channel.maximum],
            **rates,
        )

    def _read(self, name: str) -> None:
        times, values = [], []
        for _ in range(READS):
            start = time.perf_counter()
            values.append(self._device.read().values)
            times.append(time.perf_counter() - start)
        found = [[reading[channel] for reading in values] for channel in self._names]
        self.report.add(
            name,
            all(math.isfinite(value) for row in found for value in row),
            f"{READS} 次，每次中位數 {statistics.median(times) * 1000:.2f} ms，"
            f"最長 {max(times) * 1000:.2f} ms",
            seconds=times,
            volts=dict(zip(self._names, found, strict=True)),
        )

    def _busy(self) -> None:
        try:
            with self._other.connect(self._names[0]):
                reason = "另一個連線也能使用"
                passed = False
        except DeviceError as error:
            reason, passed = error.reason, "正在使用" in error.reason
        self.report.add("同時使用時說明原因", passed, reason)

    def _acquire(self, rate: float) -> None:
        start = time.perf_counter()
        samples = Acquisition(self._device, rate, COUNT).run()
        elapsed = time.perf_counter() - start
        needed = (COUNT - 1) / samples.rate
        self.report.add(
            "連續擷取",
            samples.complete and needed * 0.98 <= elapsed <= needed * 1.02 + SLACK,
            f"{len(samples)} 筆，要求 {rate:g} Hz、實際 {samples.rate:.9g} Hz，"
            f"經過 {elapsed:.2f} 秒，依取樣率需要 {needed:.2f} 秒",
            requested=rate,
            rate=samples.rate,
            elapsed=elapsed,
            notes=list(samples.notes),
            volts={name: samples.values[name].tolist() for name in self._names},
        )

    def _overflow(self, rate: float) -> None:
        pause = self._buffer * OVERDUE
        print(f"停止取回 {pause:g} 秒，確認能發現遺失…", flush=True)
        acquisition = Acquisition(self._device, rate, math.ceil(rate * pause * 3))
        acquisition.start()
        try:
            time.sleep(pause)
            acquisition.poll()
        except SampleLossError as error:
            reason, passed = error.reason, True
        except DeviceError as error:
            reason, passed = f"指出的是其他原因：{error.reason}", False
        else:
            reason, passed = "沒有發現遺失", False
        finally:
            acquisition.stop()
        self.report.add("太久沒有取回時發現遺失", passed, reason, pause=pause, rate=rate)


def ni_driver() -> Driver:
    """NI 的驅動；不能使用時說明原因。"""
    drivers = load_drivers()
    for problem in drivers.problems:
        if "nidaqmx" in str(problem):
            raise Stopped(str(problem))
    return drivers.get(DRIVER)


def require_device(driver: Driver, address: str | None) -> None:
    """沒有指定裝置時列出目前的裝置。"""
    if address is None:
        found = "".join(f"\n  {t.address}  {t.description}" for t in driver.targets())
        raise Stopped(f"以 --device 指定裝置。目前的裝置：{found or '沒有'}")


def tested(device: Device, product: str, driver: Driver) -> SimpleNamespace:
    """``finish`` 需要的裝置資料；括號中的裝置名稱不寫入實機的結果檔，型號則保留。"""
    return SimpleNamespace(
        simulated=device.imitation,
        name=f"{product}（{device.address}）",
        welcome=SimpleNamespace(board=product, firmware=f"（NI-DAQmx {driver.version}）"),
    )


def _test(args: argparse.Namespace, ask: Ask) -> int:
    driver = ni_driver()
    require_device(driver, args.device)
    from labcontrol.io.ni_daq import BUFFER_SECONDS  # 沒有套件時先說明原因

    config = DeviceConfig("NI", DRIVER, args.device, settings={"wiring": args.wiring})
    device, other = (create_device(config, driver) for _ in range(2))
    product = next(t.description for t in driver.targets() if t.address == device.address)
    print(f"{product}：{device.verification_label()}")
    details = ("", "") if device.imitation else ask_details(ask)
    started = datetime.now().astimezone()
    steps = Steps(device, other, BUFFER_SECONDS)
    problem = attempt(steps.run)
    return finish(
        "NI",
        steps.report,
        expected=steps.expected,
        problem=problem,
        device=tested(device, product, driver),
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        driver=DRIVER,
        ni_daqmx=driver.version,
        wiring=args.wiring,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NI-DAQmx 驅動的測試；只讀取，不輸出")
    parser.add_argument("--device", metavar="名稱", help="NI MAX 中的名稱，例如 Dev1；省略時列出")
    parser.add_argument(
        "--wiring", choices=("auto", "diff", "pseudo_diff", "rse", "nrse"), default="auto"
    )
    parser.add_argument(
        "--output", type=Path, metavar="檔案", help="結果檔；原廠驅動的模擬裝置預設不存檔"
    )
    return parser


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), lambda args: None)


if __name__ == "__main__":
    sys.exit(main())
