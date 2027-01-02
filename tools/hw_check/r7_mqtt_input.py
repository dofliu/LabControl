"""R7：由 MQTT 讀取感測器，依序關閉感測器、無線網路與代理伺服器，確認不使用舊的資料。

    python tools/hw_check/r7_mqtt_input.py --simulate                                 # 先練習
    python tools/hw_check/r7_mqtt_input.py --address 192.168.1.20 --topic lab/board1  # 實機

ESP32 每秒送出一個類比讀值，電腦以「MQTT（只能讀取）」的驅動讀取。程式只讀取，不輸出。接線與判讀
見 ``docs/hw_tests/R7.md``。

每個訊息含有編號與控制板開機後的時間，因此能獨立判斷驅動傳回的資料是不是舊的，不依賴驅動的說法。
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hw_common import (
    RESULTS,
    Ask,
    Report,
    Stopped,
    ask_details,
    attempt,
    finish,
    run_program,
)

from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
)
from labcontrol.io.drivers import (
    DeviceSetup,
    ListedChannel,
    gather_secrets,
    load_drivers,
)

DRIVER = "labcontrol.mqtt"
PATIENCE = 180.0
"""等待操作者關閉與恢復，各自最長幾秒。"""
PERIOD = 1.0
"""韌體送出的間隔，只用於練習的感測器。"""
MAX_AGE = 3.0
"""驅動的「資料的期限」，是送出間隔的 3 倍。"""
MARGIN = 0.5
"""判斷期限時容許的誤差，包含網路的延遲。"""
LONGEST = 2.0
"""正常時兩個訊息最長的間隔。"""
LOW, HIGH = 0.2, 2.8
"""接 GND 與 3.3 V 時的界線；ESP32 的類比輸入在兩端都不準確。"""
CHECKS = 10

CHANNELS = (
    ChannelSpec("count", ChannelKind.ANALOG, Direction.INPUT, 0.0, 1e10, "1"),
    ChannelSpec("uptime", ChannelKind.ANALOG, Direction.INPUT, 0.0, 1e10, "s"),
    ChannelSpec("volts", ChannelKind.ANALOG, Direction.INPUT, 0.0, 3.3, "V"),
)


@dataclass(frozen=True)
class Sample:
    """驅動傳回的一個讀值；``at`` 是電腦讀取的時刻。"""

    count: int
    uptime: float
    volts: float
    at: float

    @property
    def boot(self) -> float:
        """若剛剛才量測，控制板是在電腦的這個時刻開機。資料越舊，這個時刻越晚。"""
        return self.at - self.uptime

    def same(self, other: Sample) -> bool:
        return (self.count, self.uptime) == (other.count, other.uptime)


# --- 來源 ---


class Broker:
    """實際的代理伺服器。``device`` 產生驅動的裝置，``retained`` 另外查看保留的訊息。"""

    simulated = False

    def __init__(self, address: str, topic: str, user: str) -> None:
        self.address, self.board_topic, self.topic = address, topic, f"{topic}/sensor"
        self._driver = driver = load_drivers().get(DRIVER)
        settings = {s.spec.name: s.spec.default for s in driver.settings}
        self._settings = settings | {"max_age": MAX_AGE, "username": user}
        defaults = {s.spec.name: s.spec.default for s in driver.channel_settings}
        self._channels = tuple(
            ListedChannel(spec, {**defaults, "topic": self.topic, "field": spec.name})
            for spec in CHANNELS
        )
        driver.check_address(address)
        driver.check_settings(self._settings)
        for channel in self._channels:
            driver.check_channel(channel)
        (secret,) = driver.secrets
        given = ""
        if user and not os.environ.get(secret.variable(driver.type_id)):
            given = getpass.getpass("代理伺服器的密碼（不顯示，沒有時留白）：")
        self._secrets = gather_secrets(driver, {secret.name: given} if given else {})

    def _setup(self) -> DeviceSetup:
        return DeviceSetup(
            "感測器", self.address, 1.0, self._settings, self._channels, self._secrets
        )

    def device(self) -> Device:
        return self._driver.create(self._setup())

    def retained(self, live: bool = False) -> Mapping[str, Any] | None:
        """代理伺服器保留的訊息，``live`` 時也接受剛送出的；2 秒內沒有收到時是 None。"""
        from labcontrol.io.mqtt import (  # 練習時不需要 paho-mqtt
            CONNECT_TIMEOUT,
            BrokerSession,
            broker_place,
            explained,
        )

        found: list[bytes] = []
        ready = threading.Event()

        class Observer(BrokerSession):
            def _store(self, message: Any) -> None:
                if message.retain or live:
                    found.append(message.payload)
                    ready.set()

        setup = self._setup()
        session = Observer(setup)
        try:
            session.open(*broker_place(setup), [self.topic], CONNECT_TIMEOUT)
            ready.wait(2)
        except OSError as error:
            raise explained(setup, error) from error
        finally:
            session.close()
        if not found:
            return None
        try:
            value = json.loads(found[-1])
        except ValueError:
            value = None
        if not isinstance(value, dict) or not {"count", "uptime"} <= value.keys():
            raise Stopped("訊息不是 LabControl 韌體的格式；確認沒有其他裝置使用這個主題")
        return value

    def act(self, event: str) -> None:
        """由操作者執行。"""


class Practice:
    """練習用的感測器，由程式自行關閉與恢復。"""

    simulated = True

    def __init__(self) -> None:
        self.volts = 0.0
        self.broker = True
        self._boot = time.monotonic()
        self._stopped: float | None = None

    def device(self) -> Device:
        return PracticeDevice(self)

    def sample(self) -> tuple[Sample, float]:
        """最近送出的訊息，以及幾秒前送出。"""
        now = time.monotonic()
        count = int(((self._stopped or now) - self._boot) / PERIOD)
        uptime = count * PERIOD
        return Sample(count + 1, uptime, self.volts, now), now - self._boot - uptime

    def retained(self) -> Mapping[str, Any]:
        sample = self.sample()[0]
        return {"count": sample.count, "uptime": sample.uptime}

    def act(self, event: str) -> None:
        def change() -> None:
            if event == "broker":
                self.broker = False
            elif event in ("sensor", "network"):
                self._stopped = time.monotonic()
            elif event in ("GND", "3.3 V"):
                self.volts = 0.0 if event == "GND" else 3.2
            else:
                if event == "sensor on":
                    self._boot = time.monotonic()
                self.broker, self._stopped = True, None

        if event in ("sensor", "network", "broker"):
            print("（練習：1 秒後由程式關閉）", flush=True)
            threading.Timer(1, change).start()
        else:
            change()


class PracticeDevice(Device):
    simulated = True

    def __init__(self, source: Practice) -> None:
        super().__init__("模擬的感測器", CHANNELS, timeout=1.0)
        self._source = source

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        """和實際的驅動相同，等到連線之後的新訊息。"""
        first = self._source.sample()[0]
        while self._source.sample()[0].same(first):
            self._read(channels)
            time.sleep(0.02)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        if not self._source.broker:
            raise DeviceLostError("和代理伺服器的連線中斷", fix="這是練習")
        sample, age = self._source.sample()
        if age > MAX_AGE:
            raise DeviceTimeoutError(f"超過 {MAX_AGE:g} 秒沒有新的訊息", fix="這是練習")
        return Reading({channel.name: getattr(sample, channel.name) for channel in channels})

    def _write(self, values: Mapping[str, float | bool]) -> None:
        raise NotImplementedError

    def _close(self) -> None:
        pass


# --- 檢查 ---


@dataclass(frozen=True)
class Event:
    """一種中斷，以及操作的說明。``restarts`` 是控制板是否會重新開機。"""

    key: str
    stop: str
    start: str
    lost: str
    back: str
    errors: tuple[type[DeviceError], ...]
    restarts: bool = False


SENSOR = Event(
    "sensor",
    "拔除 ESP32 的電源，也就是關閉感測器。不可關閉網路與代理伺服器",
    "接回 ESP32 的電源",
    "關閉感測器後停止使用",
    "感測器恢復後使用新的讀值",
    (DeviceTimeoutError,),
    restarts=True,
)
NETWORK = Event(
    "network",
    "關閉行動熱點或無線基地台。不可拔除 ESP32 的電源，也不可停止代理伺服器",
    "開啟網路，並確認電腦回到同一個網路",
    "關閉無線網路後停止使用",
    "網路恢復後使用新的讀值",
    (DeviceTimeoutError, DeviceLostError),
)
BROKER = Event(
    "broker",
    "停止代理伺服器的程式或服務。不可關閉網路，也不可拔除 ESP32 的電源",
    "重新啟動代理伺服器",
    "停止代理伺服器時指出連線中斷",
    "代理伺服器恢復後使用新的讀值",
    (DeviceLostError,),
)


class Steps:
    """依序執行。``last`` 是最近一個新的訊息，``boot`` 是估計的開機時刻。"""

    def __init__(self, source: Broker | Practice, pin: str, ask: Ask, patience: float) -> None:
        self.report = Report()
        self._source, self._pin, self._ask, self._patience = source, pin, ask, patience
        self._device: Device | None = None
        self.last: Sample | None = None
        self.boot = 0.0

    # 讀取

    def _connect(self) -> Sample:
        self._close()
        self._device = self._source.device()
        self._device.connect(*(channel.name for channel in CHANNELS))
        return self._read()

    def _close(self) -> None:
        device, self._device = self._device, None
        if device is not None:
            with device:  # 沒有連線時不做任何事
                pass

    def _read(self) -> Sample:
        values = self._device.read().values
        return Sample(int(values["count"]), values["uptime"], values["volts"], time.monotonic())

    def _age(self, sample: Sample) -> float:
        """這個讀值是幾秒前量測的，依控制板的時間計算。"""
        return sample.boot - self.boot

    def _restarted(self, sample: Sample) -> bool:
        """控制板在上一個訊息之後才開機。編號重新計算；沒有開機時，遲到的訊息編號仍然較大。"""
        return sample.count < self.last.count and sample.boot > self.last.at - MARGIN

    def _fresh(self, sample: Sample) -> bool:
        """中斷之後的讀值是不是新的。"""
        if self._restarted(sample):
            return True
        return sample.uptime > self.last.uptime and self._age(sample) <= MAX_AGE + MARGIN

    def _collect(self, number: int, last: Sample | None = None) -> list[Sample]:
        """接著收到的 ``number`` 個新訊息；沒有新的訊息時由驅動指出。"""
        found: list[Sample] = []
        last = last or self._read()
        while len(found) < number:
            sample = self._read()
            if not sample.same(last):
                found.append(sample)
                last = sample
            time.sleep(0.02)
        return found

    # 步驟

    def run(self) -> None:
        try:
            self._normal()
            self._levels()
            for event in (SENSOR, NETWORK, BROKER):
                self._interrupt(event)
        finally:
            self._close()

    def _normal(self) -> None:
        print("\n正在讀取 10 個訊息…", flush=True)
        samples = self._collect(10, self._connect())
        self.last = samples[-1]
        self.boot = min(sample.boot for sample in samples)
        gaps = [b.uptime - a.uptime for a, b in zip(samples, samples[1:], strict=False)]
        missed = samples[-1].count - samples[0].count - len(gaps)
        oldest = max(map(self._age, samples))
        self.report.add(
            "每秒收到新的讀值",
            min(gaps) > 0 and max(gaps) <= LONGEST and oldest <= MARGIN,
            f"間隔 {min(gaps):.2f} 到 {max(gaps):.2f} 秒，延遲的變化最多 {oldest:.2f} 秒，"
            f"遺失 {missed} 個",
            gaps=gaps,
            missed=missed,
            delay=oldest,
        )

    def _levels(self) -> None:
        for name, right, limit in (
            ("GND", lambda v: v <= LOW, f"{LOW:g} V 以下"),
            ("3.3 V", lambda v: v >= HIGH, f"{HIGH:g} V 以上"),
        ):
            self._ask(f"\n把接到 {self._pin} 的電阻另一端改接 {name}，然後按 Enter：")
            self._source.act(name)
            samples = self._collect(6)[1:]  # 第一個可能在改接之前就已量測
            self.last = samples[-1]
            volts = [sample.volts for sample in samples]
            self.report.add(
                f"接到 {name} 的讀值",
                all(map(right, volts)),
                f"{min(volts):.3f} 到 {max(volts):.3f} V，預期 {limit}",
                volts=volts,
            )

    def _interrupt(self, event: Event) -> None:
        print(f"\n現在{event.stop}。不必按任何鍵。", flush=True)
        self._source.act(event.key)
        error, elapsed, oldest = self._until_lost()
        print("驅動已停止使用。先不要恢復，正在確認…", flush=True)
        again = self._retry_while_off(event)
        limit = MAX_AGE + MARGIN
        passed = isinstance(error, event.errors) and elapsed <= limit and oldest <= limit
        details = {
            "elapsed": elapsed,
            "oldest": oldest,
            "limit": limit,
            "reason": str(error),
        }
        text = (
            f"最後一個新訊息的 {elapsed:.2f} 秒後停止，使用過最舊的資料是 {oldest:.2f} 秒前，"
            f"預期都在 {limit:g} 秒以內；{error.reason}"
        )
        if event is SENSOR:
            self.report.add(event.lost, passed, text, **details)
            self._retained(again)
        else:
            if again is not None:
                text += "；重新連線時使用了舊的資料"
            self.report.add(event.lost, passed and again is None, text, **details)
        self._restore(event)

    def _until_lost(self) -> tuple[DeviceError, float, float]:
        """持續讀取到驅動指出問題：錯誤、距離最後一個新訊息幾秒，以及使用過最舊的資料。"""
        deadline = time.monotonic() + self._patience
        oldest = 0.0
        while time.monotonic() < deadline:
            try:
                sample = self._read()
            except DeviceError as error:
                return error, time.monotonic() - self.last.at, oldest
            oldest = max(oldest, self._age(sample))
            if not sample.same(self.last):
                self.last = sample
            time.sleep(0.02)
        if oldest > MAX_AGE + MARGIN:
            raise Stopped(f"驅動沒有停止，並且使用了 {oldest:.0f} 秒前的舊資料；請保留結果檔並回報")
        raise Stopped(f"{self._patience:g} 秒內一直收到新的訊息，沒有中斷")

    def _retry_while_off(self, event: Event) -> Sample | None:
        """中斷期間重新連線；應該失敗。取得舊的資料時傳回它。"""
        try:
            sample = self._connect()
        except DeviceError:
            return None
        if self._fresh(sample):
            raise Stopped("仍然收到新的訊息：只是短暫中斷，或服務自動重新啟動。檢查後重做")
        return sample

    def _retained(self, again: Sample | None) -> None:
        kept = self._source.retained()
        if kept is None:
            raise Stopped(
                "代理伺服器沒有保留訊息，無法確認是否會誤用；檢查代理伺服器是否停用保留的功能"
            )
        self.report.add(
            "重新連線時不使用保留的舊訊息",
            again is None,
            f"代理伺服器保留著第 {kept['count']:g} 個訊息，"
            + ("驅動沒有使用" if again is None else f"驅動把它當成讀值（{again.volts:.3f} V）"),
            retained=dict(kept),
        )

    def _restore(self, event: Event) -> None:
        self._ask(f"\n{event.start}，然後立即按 Enter：")
        self._source.act(f"{event.key} on")
        start = time.monotonic()
        print(f"等待新的訊息，最長 {self._patience:g} 秒…", flush=True)
        while True:
            try:
                first = self._connect()
                break
            except DeviceError as error:
                if time.monotonic() - start > self._patience:
                    raise Stopped(f"{self._patience:g} 秒內沒有恢復：{error}") from error
                time.sleep(0.5)
        waited = first.at - start
        restarted = self._restarted(first)
        fresh = self._fresh(first)
        if restarted:
            self.boot = first.boot
        samples = self._collect(5, first)
        oldest = max(self._age(sample) for sample in (first, *samples))
        fresh = fresh and oldest <= MAX_AGE + MARGIN
        self.last = samples[-1]
        if restarted:
            self.boot = min(sample.boot for sample in (first, *samples))
        text = f"{waited:.0f} 秒後恢復，" + (
            f"讀值最舊是 {max(oldest, 0):.2f} 秒前" if fresh else "使用了中斷之前的舊資料"
        )
        if restarted is not event.restarts:
            text += "；控制板" + ("重新開機過" if restarted else "沒有重新開機，電源可能沒有中斷")
        self.report.add(
            event.back,
            fresh and restarted is event.restarts,
            text,
            waited=waited,
            oldest=oldest,
            restarted=restarted,
        )


# --- 提問與存檔 ---


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R7 MQTT 輸入的測試")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--address", help="代理伺服器的位址，例如 192.168.1.20")
    where.add_argument("--simulate", action="store_true", help="使用模擬的感測器練習")
    parser.add_argument("--topic", metavar="主題", help="控制板的主題，例如 lab/board1")
    parser.add_argument("--user", metavar="帳號", default="", help="代理伺服器的帳號；密碼另外詢問")
    parser.add_argument(
        "--gpio",
        type=int,
        default=34,
        help="和韌體的 LC_MQTT_SENSOR 相同，只用於提示；預設 34",
    )
    parser.add_argument(
        "--patience", type=float, default=PATIENCE, help="等待關閉與恢復，各自最長幾秒"
    )
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _welcome(source: Broker) -> SimpleNamespace:
    """控制板的名稱與韌體。只用來辨識，因此不判斷新舊。"""
    kept = source.retained(live=True)
    if kept is None:
        raise Stopped(
            f"主題「{source.topic}」沒有任何訊息；確認韌體已設定 LC_MQTT_SENSOR、"
            "已連上代理伺服器，而且主題相同"
        )
    return SimpleNamespace(
        board=str(kept.get("board", "未知")), firmware=str(kept.get("firmware", "未知"))
    )


def _test(args: argparse.Namespace, ask: Ask) -> int:
    pin = f"GPIO{args.gpio}"
    if args.simulate:
        source: Broker | Practice = Practice()
        about = SimpleNamespace(simulated=True, name="模擬的感測器")
        details = ("", "")
        print("以下是實機的步驟；模擬的感測器不必接線，直接按 Enter 繼續。")
    else:
        source = Broker(args.address, args.topic, args.user)
        welcome = _welcome(source)
        place = f"{args.address} 的 {args.topic}"
        about = SimpleNamespace(
            simulated=False, name=f"{welcome.board}（{place}）", welcome=welcome
        )
        print(f"\n找到 {welcome.board}，韌體 {welcome.firmware}（尚未實機驗證）")
        details = ask_details(ask)
    print(
        f"\n接線：1 kΩ 到 10 kΩ 的電阻一端接 {pin}，另一端先接 GND。"
        "\n不可接 5 V；電阻使改接時不小心碰到其他腳位也不會短路。"
    )
    ask("接好後按 Enter 開始，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    steps = Steps(source, pin, ask, args.patience)
    problem = attempt(steps.run)
    return finish(
        "R7",
        steps.report,
        expected=CHECKS,
        problem=problem,
        device=about,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        driver=DRIVER,
        max_age=MAX_AGE,
        wiring={"input_pin": pin},
    )


def _problem(args: argparse.Namespace) -> str | None:
    if args.address is not None and not args.topic:
        return "--address 須和 --topic 一起使用"
    if 1 <= args.patience <= 3600:
        return None
    return "--patience 須在 1 到 3600 之間"


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), _problem)


if __name__ == "__main__":
    sys.exit(main())
