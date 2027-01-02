"""MQTT 驅動：訂閱主題，把訊息中的數值當成輸入通道，只能讀取。

輸出須由裝置端確認，因此使用控制板的通訊協定，在 ``io/mqtt_board.py``；和代理伺服器連線的部分共用。

和讀取控制板不同，資料由感測器自己決定何時送出，經由代理伺服器轉送，因此讀值是最近一次收到的
訊息。代理伺服器會在訂閱後立即傳來保留的舊訊息，內容可能是很久以前的，一律不當成讀值。

只在本機的代理伺服器測試過，尚未實機驗證。需要選用套件 paho-mqtt。
"""

from __future__ import annotations

import json
import math
import re
import secrets
import socket
import ssl
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, NoReturn

from labcontrol.core.errors import MissingDependencyError, visible
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Conversion, conversion, entered_temperature
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
)
from labcontrol.io.drivers import DeviceSetup, Driver, ListedChannel, Secret, Setting, Target
from labcontrol.io.network import CONNECT_TIMEOUT, parse_address, resolve

try:
    from paho.mqtt.client import Client, MQTTMessage
    from paho.mqtt.enums import CallbackAPIVersion
except ImportError as error:  # 也包含 2.0 以前的版本
    raise MissingDependencyError(
        f"MQTT 需要的套件 paho-mqtt 無法使用（{error}）",
        fix='執行 pip install "paho-mqtt>=2.1,<3"',
    ) from error

PORT, TLS_PORT = 1883, 8883
"""沒有填寫連接埠號碼時使用，是 IANA 指定給 MQTT 的號碼。"""

KEEPALIVE = 5
"""幾秒沒有送出任何內容就詢問代理伺服器；再過相同的時間仍沒有回應時視為連線中斷。"""

_NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", re.ASCII)
_STATES = {"true": True, "on": True, "1": True, "false": False, "off": False, "0": False}
_SHOWN = 40


# 訊息的內容


def _shown(value: object) -> str:
    """訊息的內容來自別人，因此只顯示開頭，並去除控制字元。"""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return visible(text if len(text) <= _SHOWN else f"{text[:_SHOWN]}…")


class _Unusable(Exception):
    """訊息的內容不能使用的原因。"""


@dataclass
class _Message:
    """一個訊息與收到的時間。只在讀取時解析，因此不拖慢接收。"""

    payload: bytes
    monotonic: float = field(default_factory=time.monotonic)
    clock: float = field(default_factory=time.time)
    _json: Any = None
    _parsed: bool = False

    @property
    def age(self) -> float:
        """收到之後經過幾秒。電腦休眠時單調時鐘可能停止，因此也比較日期時間，取較長的。"""
        return max(time.monotonic() - self.monotonic, time.time() - self.clock)

    @property
    def text(self) -> str:
        try:
            return self.payload.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise _Unusable("不是 UTF-8 的文字") from None

    def find(self, path: str) -> Any:
        """JSON 中的欄位；``path`` 以句點分開各層，清單使用由 0 開始的編號。"""
        if not self._parsed:
            try:
                self._json = json.loads(self.text, parse_constant=_refuse_constant)
            except (ValueError, RecursionError):
                raise _Unusable(f"「{_shown(self.text)}」不是正確的 JSON") from None
            self._parsed = True
        value = self._json
        for name in path.split("."):
            if isinstance(value, dict) and name in value:
                value = value[name]
            elif isinstance(value, list) and re.fullmatch(r"[0-9]{1,9}", name):
                if int(name) >= len(value):
                    raise _Unusable(f"的欄位「{path}」不存在，清單只有 {len(value)} 項")
                value = value[int(name)]
            else:
                raise _Unusable(f"沒有欄位「{path}」")
        return value


def _refuse_constant(name: str) -> NoReturn:
    raise ValueError(name)  # NaN 與 Infinity 不屬於 JSON，也不能當成讀值


def _number(value: object) -> float | int:
    if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Unusable(f"的內容「{_shown(value)}」不是數值")
    try:
        finite = math.isfinite(value)
    except OverflowError:  # 太大的整數
        finite = False
    if not finite:
        raise _Unusable("的數值太大")
    return value


def _state(value: object) -> bool:
    found = _STATES.get(str(value).strip().lower()) if isinstance(value, (bool, int, str)) else None
    if found is None:
        raise _Unusable(f"的內容「{_shown(value)}」不是 true、false、ON、OFF、1 或 0")
    return found


def _iso_seconds(value: object) -> float:
    try:
        moment = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        moment = None
    if moment is None:
        raise _Unusable(f"的時間「{_shown(value)}」不是 ISO 8601 的寫法")
    if moment.tzinfo is None:  # 不猜測是哪一個時區
        raise _Unusable(f"的時間「{_shown(value)}」沒有時區")
    return moment.timestamp()


_TIMES: Mapping[str, Callable[[object], float]] = {
    "unix": lambda value: float(_number(value)),
    "unix_ms": lambda value: _number(value) / 1000,
    "iso": _iso_seconds,
}


@dataclass(frozen=True)
class _Source:
    """一個通道的值在哪個主題的哪裡。``scale`` 把訊息的單位換成通道的單位。"""

    spec: ChannelSpec
    topic: str
    path: str
    time_path: str
    time_format: str
    scale: Conversion | None

    @classmethod
    def of(cls, channel: ListedChannel) -> _Source:
        """由設定產生；內容有問題時丟出 ``DeviceError``。"""
        spec, settings = channel.spec, channel.settings
        if spec.direction is Direction.OUTPUT:
            raise ChannelError(
                "是輸出，但 MQTT 只能讀取：代理伺服器收到命令，不代表有裝置收到",
                fix="改為輸入；需要輸出時，改用「網路控制板（MQTT）」等控制板的驅動",
            )
        _check_topic(settings["topic"])
        for label, path in (("欄位", settings["field"]), ("時間的欄位", settings["time_field"])):
            if path and not all(path.split(".")):
                raise ChannelError(
                    f"的{label}「{path}」不合規定", fix="以句點分開各層，例如 sensor.temperature"
                )
        unit = settings["unit"].strip()
        scale = None
        if unit:
            if spec.kind is not ChannelKind.ANALOG:
                raise ChannelError(f"是{spec.label}，不能設定訊息的單位", fix="把訊息的單位留白")
            scale = conversion(unit, spec.unit, entered_temperature(unit))
        return cls(
            spec,
            settings["topic"],
            settings["field"],
            settings["time_field"],
            settings["time_format"],
            scale,
        )

    def value(self, message: _Message) -> float | int | bool:
        raw = message.find(self.path) if self.path else message.text
        if self.spec.kind is ChannelKind.DIGITAL:
            return _state(raw)
        number = _number(raw)
        return number if self.scale is None else self.scale.apply(number)

    def time(self, message: _Message) -> float | None:
        """訊息記載的時間，是 1970 年起的秒數；沒有設定欄位時是 None。"""
        if not self.time_path:
            return None
        return _TIMES[self.time_format](message.find(self.time_path))


def _check_topic(topic: str) -> None:
    def require(condition: bool, reason: str, fix: str) -> None:
        if not condition:
            raise ChannelError(f"的主題「{visible(topic)}」{reason}", fix=fix)

    require(
        topic.isprintable() and topic == topic.strip(), "含有多餘的空白或控制字元", "移除這些字元"
    )
    require(
        not {"+", "#"} & set(topic),
        "含有萬用字元，無法確定是哪一個感測器",
        "填入完整的主題，不使用 + 與 #；每個感測器各列一個通道",
    )
    require(len(topic.encode()) <= 65535, "太長", "改用較短的主題")
    require(not topic.startswith("$share/"), "是共用的訂閱，會漏掉訊息", "移除 $share 與群組名稱")


# 連線


class BrokerSession(ABC):
    """和代理伺服器的一次連線。套件在自己的執行緒接收，只有這裡的資料會被兩個執行緒使用。

    每次連線各有一個，因此先前的連線遲到的訊息不會混入。中斷後不自動重新連線，由使用者決定。
    ``setup`` 須包含 ``BROKER_SETTINGS`` 與密碼。
    """

    def __init__(self, setup: DeviceSetup) -> None:
        self._changed = threading.Condition()
        self._answer: Any = None  # 代理伺服器對連線的回答
        self._granted: list[Any] | None = None  # 對每個訂閱的回答
        self._lost = ""
        self._client = client = Client(
            CallbackAPIVersion.VERSION2,
            client_id=f"labcontrol-{secrets.token_hex(6)}",  # 相同的代號會使先前的連線中斷
            reconnect_on_failure=False,
        )
        client.on_connect = self._connected
        client.on_subscribe = self._subscribed
        client.on_disconnect = self._disconnected
        client.on_message = self._received
        client.on_socket_open = _send_at_once
        if setup.settings["username"]:
            client.username_pw_set(setup.settings["username"], setup.secrets.get("password"))
        if setup.settings["tls"]:
            client.tls_set_context(_tls_context(setup.settings["ca_file"].strip()))

    # 由套件的執行緒呼叫

    def _connected(self, client: Client, data: Any, flags: Any, code: Any, extra: Any) -> None:
        with self._changed:
            self._answer = code
            self._changed.notify_all()

    def _subscribed(self, client: Client, data: Any, mid: int, codes: list, extra: Any) -> None:
        with self._changed:
            self._granted = codes
            self._changed.notify_all()

    def _disconnected(self, client: Client, data: Any, flags: Any, code: Any, extra: Any) -> None:
        with self._changed:
            self._lost = str(code)
            self._changed.notify_all()

    def _received(self, client: Client, data: Any, message: MQTTMessage) -> None:
        with self._changed:
            self._store(message)
            self._changed.notify_all()

    @abstractmethod
    def _store(self, message: MQTTMessage) -> None:
        """保存收到的訊息；呼叫時已取得 ``_changed``。"""

    # 由使用裝置的執行緒呼叫

    def open(self, host: str, port: int, topics: list[str], seconds: float) -> None:
        places = resolve(host, port, socket.SOCK_STREAM, seconds)
        # 套件會依序嘗試每個位址，各等待這麼久。
        self._client.connect_timeout = seconds / len(places)
        self._client.connect(host, port, keepalive=KEEPALIVE)
        self._client.loop_start()
        self._wait(lambda: self._answer is not None, seconds)
        if self._answer.is_failure:
            raise _refused(self._answer)
        if not topics:
            return
        self._client.subscribe([(topic, 0) for topic in topics])
        self._wait(lambda: self._granted is not None, seconds)
        for topic, code in zip(topics, self._granted, strict=True):
            if code.is_failure:
                raise DeviceError(
                    f"代理伺服器不允許訂閱主題「{topic}」",
                    fix="檢查主題，或在代理伺服器開放這個帳號讀取它",
                )

    def _wait(self, ready: Callable[[], bool], seconds: float) -> None:
        with self._changed:
            if not self._changed.wait_for(lambda: ready() or self._lost, seconds):
                raise TimeoutError
            if not ready():
                raise ConnectionResetError(self._lost)

    def close(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()


def _send_at_once(client: Client, data: Any, connection: Any) -> None:
    """否則作業系統會把很短的訊息留著，等待前一個的確認。"""
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _Inbox(BrokerSession):
    """保留每個主題最近的訊息。"""

    def __init__(self, setup: DeviceSetup) -> None:
        super().__init__(setup)
        self._messages: dict[str, _Message] = {}
        self._retained: set[str] = set()

    def _store(self, message: MQTTMessage) -> None:
        if message.retain:
            self._retained.add(message.topic)
        else:
            self._messages[message.topic] = _Message(message.payload)

    def latest(self, topics: set[str], seconds: float = 0.0) -> Mapping[str, _Message]:
        """各主題最近的訊息。還沒有收到時最多等待 ``seconds`` 秒，之後仍沒有的不在其中。"""
        with self._changed:
            self._changed.wait_for(lambda: self._lost or topics <= self._messages.keys(), seconds)
            if self._lost:
                raise DeviceLostError(
                    f"和代理伺服器的連線中斷（{self._lost}）",
                    fix="檢查代理伺服器與網路，關閉後再重新連線",
                )
            return {topic: self._messages[topic] for topic in topics & self._messages.keys()}

    def only_retained(self, topic: str) -> bool:
        with self._changed:
            return topic in self._retained and topic not in self._messages


def _tls_context(ca_file: str) -> ssl.SSLContext:
    try:
        return ssl.create_default_context(cafile=ca_file or None)
    except OSError as error:  # 包含檔案內容不正確的 SSLError
        raise DeviceError(
            f"無法使用憑證檔「{ca_file}」（{error}）",
            fix="填入 PEM 格式的憑證檔；使用公開的憑證機構時留白",
        ) from error


def _refused(code: Any) -> DeviceError:
    reason = str(code)
    if code.value in (134, 135):  # 帳號或密碼錯誤、沒有授權；套件把 3.1.1 版的代碼換成 5 版
        return DeviceError(
            f"代理伺服器不接受這個帳號或密碼（{reason}）",
            fix="檢查裝置設定中的帳號與輸入的密碼；兩者都留白代表不使用帳號",
        )
    return DeviceError(
        f"代理伺服器拒絕連線（{reason}）", fix="檢查代理伺服器的紀錄，確認它接受 MQTT 3.1.1"
    )


def explained(setup: DeviceSetup, error: OSError) -> DeviceError:
    """無法和代理伺服器連線的原因。"""
    address, tls, port = setup.address.strip(), setup.settings["tls"], broker_place(setup)[1]
    if isinstance(error, ssl.SSLCertVerificationError):
        return DeviceError(
            f"無法確認代理伺服器「{address}」的憑證（{error.verify_message}）",
            fix="確認位址和憑證中的名稱相同；自行簽發的憑證須在「憑證檔」填入憑證機構的檔案",
        )
    if isinstance(error, TimeoutError):
        return DeviceTimeoutError(
            f"代理伺服器「{address}」在 {CONNECT_TIMEOUT:g} 秒內沒有回應",
            fix="確認代理伺服器正在執行、位址正確，並檢查防火牆",
        )
    if isinstance(error, ConnectionRefusedError):
        return DeviceError(
            f"「{address}」拒絕連線，連接埠號碼 {port} 沒有程式在使用",
            fix="確認代理伺服器正在執行且號碼正確；它可能只接受同一台電腦的連線",
        )
    if isinstance(error, (ConnectionError, ssl.SSLError)):
        other = "關閉" if tls else "開啟"
        return DeviceLostError(
            f"連接「{address}」時中斷（{error}）",
            fix=f"確認這個號碼是 MQTT 代理伺服器，並試著{other}「加密連線」",
        )
    return DeviceError(f"無法連接「{address}」（{error}）", fix="檢查電腦的網路連線、位址與防火牆")


# 裝置與驅動


class MqttDevice(Device):
    """訂閱一個代理伺服器的多個主題。由 ``MqttDriver`` 產生。"""

    def __init__(self, setup: DeviceSetup) -> None:
        super().__init__(
            setup.name, (channel.spec for channel in setup.channels), timeout=setup.timeout
        )
        self._setup = setup
        self._sources = {channel.spec.name: _Source.of(channel) for channel in setup.channels}
        self.max_age: float = setup.settings["max_age"]
        self._session: _Inbox | None = None

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        """連線、訂閱，並等到每個通道都有新的資料，因此最多等待 ``max_age`` 再加上連線的時間。"""
        host, port = broker_place(self._setup)
        topics = {self._sources[channel.name].topic for channel in channels}
        self._session = session = _Inbox(self._setup)
        try:
            session.open(host, port, sorted(topics), CONNECT_TIMEOUT)
        except OSError as error:
            raise explained(self._setup, error) from error
        session.latest(topics, self.max_age)
        self._read(channels)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        """最近一次收到的值，不等待。``Reading.time`` 是其中最早的來源時間。"""
        sources = [self._sources[channel.name] for channel in channels]
        messages = self._session.latest({source.topic for source in sources})
        values, times = {}, []
        for source in sources:
            message = messages.get(source.topic)
            if message is None or message.age > self.max_age:
                raise self._silent(source, message)
            try:
                values[source.spec.name] = source.value(message)
                moment = source.time(message)
            except _Unusable as error:
                raise DeviceDataError(
                    f"收到的訊息{error}（主題「{source.topic}」）",
                    fix="檢查感測器送出的內容，以及裝置設定中這個通道的欄位與種類",
                    channel=source.spec.name,
                ) from error
            if moment is not None:
                self._check_time(source, moment)
            times.append(moment)
        known = bool(times) and None not in times
        return Reading(values, min(times) if known else None)

    def _silent(self, source: _Source, message: _Message | None) -> DeviceError:
        where = f"（主題「{source.topic}」）"
        if message is not None:
            reason = f"已經 {message.age:.3g} 秒沒有新的訊息，超過 {self.max_age:g} 秒{where}"
        elif self._session.only_retained(source.topic):
            reason = (
                f"只有代理伺服器保留的舊訊息，{self.max_age:g} 秒內沒有新的訊息；"
                f"舊訊息不能當成目前的讀值{where}"
            )
        else:
            reason = f"{self.max_age:g} 秒內沒有收到任何訊息{where}"
        return DeviceTimeoutError(
            reason,
            fix="確認感測器正在送出資料且主題的大小寫相同；送出的間隔較長時，加長「資料的期限」",
            channel=source.spec.name,
        )

    def _check_time(self, source: _Source, moment: float) -> None:
        late = time.time() - moment
        if abs(late) <= self.max_age:
            return
        clocks = "確認感測器和電腦的時鐘都已校時，且「時間的格式」正確"
        if late > 0:
            raise DeviceTimeoutError(
                f"訊息記載的時間是 {late:.3g} 秒前，超過 {self.max_age:g} 秒"
                f"（主題「{source.topic}」）",
                fix=f"{clocks}；感測器可能送出了先前累積的資料",
                channel=source.spec.name,
            )
        raise DeviceDataError(
            f"訊息記載的時間比電腦晚 {-late:.3g} 秒（主題「{source.topic}」）",
            fix=clocks,
            channel=source.spec.name,
        )

    def _write(self, values: Mapping[str, float | bool]) -> None:
        raise ChannelError("MQTT 只能讀取", fix="改用網路控制板")  # 沒有看門狗，不會走到這裡

    def _close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.close()


def _text(name: str, label: str, description: str) -> ParamSpec:
    return ParamSpec(name, label, "", kind=ParamKind.TEXT, description=description)


BROKER_SETTINGS = (
    Setting(_text("username", "帳號", "代理伺服器不需要帳號時留白")),
    Setting(
        ParamSpec(
            "tls",
            "加密連線",
            False,
            kind=ParamKind.BOOLEAN,
            description="使用 TLS；沒有使用時，密碼與資料都沒有加密",
        )
    ),
    Setting(_text("ca_file", "憑證檔", "自行簽發憑證時，憑證機構的 PEM 檔；其他情形留白")),
)
BROKER_PASSWORD = Secret("password", "密碼", required=False)


def broker_place(setup: DeviceSetup) -> tuple[str, int]:
    """代理伺服器的主機與號碼。"""
    return parse_address(setup.address.strip(), TLS_PORT if setup.settings["tls"] else PORT)


def check_account(driver: Driver, setup: DeviceSetup) -> None:
    if setup.secrets.get(BROKER_PASSWORD.name) and not setup.settings["username"]:
        raise DeviceError(
            "提供了密碼，但裝置設定沒有填寫帳號",
            fix="在裝置設定填寫帳號；不需要帳號時，清除密碼與環境變數 "
            + BROKER_PASSWORD.variable(driver.type_id),
        )


class MqttDriver(Driver):
    type_id = "labcontrol.mqtt"
    name = "MQTT（只能讀取）"
    device = MqttDevice
    settings = (
        Setting(
            ParamSpec(
                "max_age",
                "資料的期限",
                5.0,
                unit="s",
                minimum=0.0,
                exclusive_minimum=True,
                description="超過這段時間沒有新的訊息就停止使用；至少是感測器送出間隔的 2 倍",
            )
        ),
        *BROKER_SETTINGS,
    )
    channel_settings = (
        Setting(_text("topic", "主題", "感測器送出資料的完整主題，例如 lab/tank/level"), True),
        Setting(
            _text("field", "欄位", "訊息是 JSON 時填寫，例如 sensor.temperature；只有數字時留白")
        ),
        Setting(_text("unit", "訊息的單位", "和通道不同時填寫，例如 degC，由程式換算")),
        Setting(_text("time_field", "時間的欄位", "JSON 中量測時間的欄位，用來檢查新舊；可留白")),
        Setting(
            ParamSpec(
                "time_format",
                "時間的格式",
                "unix",
                kind=ParamKind.CHOICE,
                choices={
                    "unix": "1970 年起的秒數",
                    "unix_ms": "1970 年起的毫秒數",
                    "iso": "ISO 8601，須含時區",
                },
                description="有填寫時間的欄位時使用",
            )
        ),
    )
    secrets = (BROKER_PASSWORD,)
    example = "192.168.1.20"
    searchable = False

    def targets(self) -> tuple[Target, ...]:
        return ()

    def check_address(self, address: str) -> None:
        parse_address(address, PORT)

    def check_channel(self, channel: ListedChannel) -> None:
        _Source.of(channel)

    def _create(self, setup: DeviceSetup) -> MqttDevice:
        check_account(self, setup)
        return MqttDevice(setup)
