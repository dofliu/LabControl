"""以 MQTT 連接控制板：經由代理伺服器的主題，傳送和網路控制板相同的通訊協定。

代理伺服器確認收到命令，不代表有任何裝置收到，因此只採用控制板自己傳回、附有識別碼的回應。規格見
``docs/PROTOCOL.md`` 第 12 節。只以本機的代理伺服器，和在電腦上執行的韌體測試過，尚未實機驗證。
"""

from __future__ import annotations

import re
import secrets
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from labcontrol.core.errors import SpecError, visible
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.io.authentication import Key
from labcontrol.io.board import BoardDevice, Link, refuse_bad_channels
from labcontrol.io.device import ChannelSpec, DeviceError, DeviceLostError, DeviceTimeoutError
from labcontrol.io.drivers import DeviceSetup, Driver, Secret, Setting, Target

# 沒有安裝 paho-mqtt 時，由這個模組說明原因。
from labcontrol.io.mqtt import (
    BROKER_PASSWORD,
    BROKER_SETTINGS,
    PORT,
    BrokerSession,
    broker_place,
    check_account,
    explained,
)
from labcontrol.io.network import CONNECT_TIMEOUT, greet, insist, parse_address
from labcontrol.io.protocol import Welcome

if TYPE_CHECKING:
    from paho.mqtt.client import MQTTMessage

MAX_TOPIC = 64
"""控制板保留給主題的長度，和 ``mqtt_link.h`` 相同。"""

_TOPIC = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*", re.ASCII)


def check_topic(topic: str) -> None:
    if len(topic) > MAX_TOPIC or not _TOPIC.fullmatch(topic):
        raise DeviceError(
            f"控制板的主題「{visible(topic)}」不合規定",
            fix=f"使用 1 到 {MAX_TOPIC} 個英文字母、數字或 _ . - ，以 / 分開各層，例如 lab/board1",
        )


class MqttTransport(BrokerSession):
    """每個訊息是一個完整的封包。回應送到這次連線自己的主題，因此不會收到別台電腦的。

    ``name`` 是主題中這次連線的名稱，只有接續先前的連線時才指定。
    """

    def __init__(self, setup: DeviceSetup, name: str | None = None) -> None:
        super().__init__(setup)
        self.name, topic = name or secrets.token_hex(8), setup.settings["topic"]
        self._request, self._reply = f"{topic}/request/{self.name}", f"{topic}/reply/{self.name}"
        self._replies: deque[bytes] = deque(maxlen=256)  # 別人也能送到這個主題，因此不可無限保留
        self._setup = setup

    def start(self) -> None:
        """連到代理伺服器並訂閱回應的主題；還不知道控制板是否存在。"""
        host, port = broker_place(self._setup)
        self.open(host, port, [self._reply], CONNECT_TIMEOUT)

    def _store(self, message: MQTTMessage) -> None:
        if not message.retain:
            self._replies.append(message.payload)

    def _require_connection(self) -> None:
        if self._lost:
            raise ConnectionResetError(f"代理伺服器的連線中斷：{self._lost}")

    def send(self, data: bytes) -> None:
        with self._changed:
            self._require_connection()
        # 不使用 QoS 1：它只確認代理伺服器收到，而且重送會使過期的命令較晚到達。
        self._client.publish(self._request, data, qos=0, retain=False)

    def receive(self, timeout: float) -> bytes:
        with self._changed:
            self._changed.wait_for(lambda: self._replies or self._lost, timeout)
            if self._replies:
                return self._replies.popleft()
            self._require_connection()
            return b""


class MqttBoardDevice(BoardDevice):
    """經由代理伺服器連接的控制板；由 ``MqttBoardDriver`` 產生。"""

    def __init__(
        self, setup: DeviceSetup, key: Key, welcome: Welcome, channels: tuple[ChannelSpec, ...]
    ) -> None:
        where = f"{setup.address.strip()} 的 {setup.settings['topic']}"
        super().__init__(where, welcome, channels, timeout=setup.timeout)
        self._setup, self._key = setup, key

    def _connect(self) -> Link:
        return _connect(self._setup, self._key)

    def _set_up(self, link: Link, action: Callable[[], None]) -> None:
        try:
            insist(link.client, action, CONNECT_TIMEOUT)
        except TimeoutError as error:
            raise _silent(self._setup) from error


def _connect(setup: DeviceSetup, key: Key) -> Link:
    transport = MqttTransport(setup)
    try:
        try:
            transport.start()
        except OSError as error:
            raise explained(setup, error) from error
        try:
            return greet(transport, setup.timeout, key, CONNECT_TIMEOUT)
        except TimeoutError as error:
            raise _silent(setup) from error
        except OSError as error:
            raise DeviceLostError(
                f"連接控制板時中斷（{error}）", fix="檢查代理伺服器與網路，再試一次"
            ) from error
    except BaseException:
        transport.close()
        raise


def _silent(setup: DeviceSetup) -> DeviceError:
    return DeviceTimeoutError(
        f"已連上代理伺服器，但主題「{setup.settings['topic']}」的控制板"
        f"在 {CONNECT_TIMEOUT:g} 秒內沒有回應",
        fix="確認控制板已通電並連上同一個代理伺服器、主題的大小寫相同，"
        "且代理伺服器允許兩邊的帳號讀寫這個主題",
    )


class MqttBoardDriver(Driver):
    type_id = "labcontrol.mqtt_board"
    name = "網路控制板（MQTT）"
    device = MqttBoardDevice
    settings = (
        Setting(
            ParamSpec(
                "topic",
                "控制板的主題",
                "",
                kind=ParamKind.TEXT,
                description="和控制板中設定的相同，例如 lab/board1；每塊控制板使用不同的主題",
            ),
            True,
        ),
        *BROKER_SETTINGS,
    )
    secrets = (Secret("key", "金鑰"), replace(BROKER_PASSWORD, label="代理伺服器的密碼"))
    example = "192.168.1.20"
    searchable = False
    place_settings = ("topic",)

    def targets(self) -> tuple[Target, ...]:
        return ()

    def check_address(self, address: str) -> None:
        parse_address(address, PORT)

    def check_settings(self, settings: Mapping[str, Any]) -> None:
        check_topic(settings["topic"])

    def _create(self, setup: DeviceSetup) -> MqttBoardDevice:
        check_account(self, setup)
        key = Key(setup.secrets["key"])
        link = _connect(setup, key)
        link.transport.close()
        try:
            return MqttBoardDevice(setup, key, link.welcome, link.channels)
        except SpecError as error:
            raise refuse_bad_channels(f"「{setup.settings['topic']}」", error) from error
