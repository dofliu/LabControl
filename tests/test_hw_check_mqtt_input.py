"""實機測試程式 R7：本機的代理伺服器，和在電腦上編譯、定期送出讀值的 ESP32 韌體。

沒有經過無線網路，也沒有使用任何實際的控制板。送出的間隔與期限都縮短，其餘和實機相同。
"""

import json
import re
import shutil
import threading
import time

import pytest

pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import (
    HOST,
    PASSWORD,
    USER,
    RunningBroker,
    RunningMosquitto,
    Sensor,
    free_port,
)
from test_firmware import libraries  # noqa: F401
from test_hw_check import answers, data_of, failed, loaded, saved
from test_mqtt_board import Board

from labcontrol.io import mqtt

TOPIC = "lab/board1"
SECRET = "LABCONTROL_MQTT_PASSWORD"
BROKERS = {"amqtt": RunningBroker, "mosquitto": RunningMosquitto}
NAMES = [
    "每秒收到新的讀值",
    "接到 GND 的讀值",
    "接到 3.3 V 的讀值",
    "關閉感測器後停止使用",
    "重新連線時不使用保留的舊訊息",
    "感測器恢復後使用新的讀值",
    "關閉無線網路後停止使用",
    "網路恢復後使用新的讀值",
    "停止代理伺服器時指出連線中斷",
    "代理伺服器恢復後使用新的讀值",
]


@pytest.fixture
def r7(monkeypatch, tmp_path):
    monkeypatch.delenv(SECRET, raising=False)
    module = loaded("r7_mqtt_input", monkeypatch, tmp_path)
    for name, value in {
        "PERIOD": 0.1,
        "MAX_AGE": 0.8,
        "MARGIN": 0.3,
        "LONGEST": 0.6,
    }.items():
        monkeypatch.setattr(module, name, value)
    return module


class Site:
    """代理伺服器與控制板。操作者的動作在提示之後 0.2 秒發生。"""

    def __init__(self, library, make=RunningBroker, **options):
        self._library, self._make, self._options = library, make, options
        self.port = free_port()
        self.broker = make(port=self.port)
        self.board = None
        self.power()
        self.volts(0.02)

    def power(self):
        self.board = Board(
            self._library,
            self.port,
            pace=10,
            topic=TOPIC,
            sensor=(34, 1000),
            **self._options,
        ).ready()

    def unplug(self):
        self.board.stop()

    def volts(self, value):
        self.board.firmware.inputs["AI34"] = value
        return ""

    def start_broker(self):
        self.broker = self._make(port=self.port)

    def act(self, event):
        """測試程式印出提示後呼叫。"""
        actions = {
            "sensor": self.unplug,
            "network": lambda: self.board.pause.set(),
            "broker": lambda: self.broker.stop(),
        }
        if event in actions:
            threading.Timer(0.2, actions[event]).start()

    def script(self, *head):
        return answers(
            *(head or ("ESP32 開發板", "", "")),
            lambda: self.volts(0.02),
            lambda: self.volts(3.15),
            lambda: self.power() or "",
            lambda: self.board.pause.clear() or "",
            lambda: self.start_broker() or "",
        )

    def run(self, r7, ask, *arguments):
        r7.Broker.act = lambda _, event: self.act(event)
        place = [
            "--address",
            f"{HOST}:{self.port}",
            "--topic",
            TOPIC,
            "--patience",
            "15",
        ]
        code = r7.main([*place, *arguments], ask)
        return code, saved(r7)[1]

    def finish(self):
        self.board.stop()
        self.broker.stop()


@pytest.fixture
def site(libraries):  # noqa: F811
    made = []

    def make(**options):
        made.append(Site(libraries["ESP32"], **options))
        return made[-1]

    yield make
    for each in made:
        each.finish()


def test_practice_completes(r7, tmp_path, capsys):
    path = tmp_path / "result.json"
    ask = answers(*[""] * 6)
    code = r7.main(["--simulate", "--output", str(path)], ask)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert failed(result) == [] and code == 0 and ask.left == []
    assert [check["name"] for check in result["checks"]] == NAMES
    assert result["simulated"] and result["driver"] is None
    assert "不能當成實機驗證" in capsys.readouterr().out


@pytest.mark.parametrize("kind", BROKERS)
def test_completes(r7, site, kind):
    if kind == "mosquitto" and shutil.which("mosquitto") is None:
        pytest.skip("沒有安裝 mosquitto，只以 amqtt 測試")
    here = site(make=BROKERS[kind])
    ask = here.script()
    code, result = here.run(r7, ask)
    assert result["problem"] is None and failed(result) == [] and code == 0 and ask.left == []
    assert [check["name"] for check in result["checks"]] == NAMES
    assert result["driver"] == "labcontrol.mqtt" and result["board"] == "ESP32，韌體 0.7.0"
    assert result["board_model"] == "ESP32 開發板" and result["wiring"] == {"input_pin": "GPIO34"}
    assert data_of(result, NAMES[1])["volts"] == [0.02] * 5
    assert data_of(result, NAMES[2])["volts"] == [3.15] * 5
    # 停止使用的時刻由期限決定；代理伺服器關閉連線時不必等到期限。
    for name in (NAMES[3], NAMES[6]):
        assert 0.75 <= data_of(result, name)["elapsed"] <= 1.1
    assert data_of(result, NAMES[8])["elapsed"] < 0.7
    restarted = [data_of(result, NAMES[i])["restarted"] for i in (5, 7, 9)]
    assert restarted == [True, False, False]
    text = json.dumps(result, ensure_ascii=False)
    assert HOST not in text and TOPIC not in text and str(here.port) not in text


def test_with_an_account(r7, site, tmp_path, monkeypatch, capsys):
    from pwdlib.hashers.argon2 import Argon2Hasher

    accounts = tmp_path / "accounts"
    accounts.write_text(f"{USER}:{Argon2Hasher().hash(PASSWORD)}\n")
    plugins = {"amqtt.plugins.authentication.FileAuthPlugin": {"password_file": str(accounts)}}
    here = site(
        make=lambda port: RunningBroker(plugins, port=port),
        user=USER,
        password=PASSWORD,
    )
    monkeypatch.setattr("getpass.getpass", lambda prompt: PASSWORD)
    code, result = here.run(r7, here.script(), "--user", USER)
    assert code == 0
    del result["tester"]  # 欄位的名稱和測試用的帳號相同
    text = json.dumps(result)
    assert USER not in text and PASSWORD not in text
    assert PASSWORD not in "".join(capsys.readouterr())


def test_finds_a_driver_that_uses_retained_messages(r7, site, monkeypatch):
    """把保留的訊息當成新收到的。"""

    def careless(self, message):
        self._messages[message.topic] = mqtt._Message(message.payload)

    monkeypatch.setattr(mqtt._Inbox, "_store", careless)
    here = site()
    code, result = here.run(r7, here.script())
    assert code == 1 and NAMES[4] in failed(result)
    assert NAMES[3] not in failed(result)  # 連線中的期限仍然有效


def test_finds_a_driver_that_ignores_the_age(r7, site, monkeypatch):
    monkeypatch.setattr(mqtt._Message, "age", 0.0)
    here = site()
    code, result = here.run(r7, here.script(), "--patience", "2")
    assert code == 1 and len(result["checks"]) == 3
    assert re.search(r"使用了 \d+ 秒前的舊資料", result["problem"])


def test_finds_data_from_before_the_outage(r7, site, monkeypatch):
    """網路恢復時送達中斷之前量測的訊息；驅動無法分辨，測試程式由控制板的時間指出。"""
    here = site()
    original, late = r7.Steps._connect, []

    def connect(self):
        sample = original(self)
        if not late:
            return sample
        late.clear()
        return r7.Sample(self.last.count + 1, self.last.uptime + 0.1, sample.volts, sample.at)

    monkeypatch.setattr(r7.Steps, "_connect", connect)
    ask = here.script()
    ask.left[6] = lambda: here.board.pause.clear() or late.append(True) or ""
    code, result = here.run(r7, ask)
    assert code == 1 and failed(result) == [NAMES[7]]
    assert data_of(result, NAMES[7])["restarted"] is False


def test_network_loss_is_not_a_stopped_broker(r7, site):
    """操作者關閉的是網路：驅動等到資料太舊才停止，沒有指出連線中斷。"""
    here = site()
    original = here.act
    here.act = lambda event: original("network" if event == "broker" else event)
    ask = here.script()
    ask.left[7] = lambda: here.board.pause.clear() or ""
    code, result = here.run(r7, ask)
    assert code == 1 and failed(result) == [NAMES[8]]


def test_a_floating_or_wrong_wire_does_not_pass(r7, site):
    here = site()
    ask = here.script()
    ask.left[3] = ask.left[4] = lambda: here.volts(1.4)
    code, result = here.run(r7, ask)
    assert code == 1 and failed(result) == [NAMES[1], NAMES[2]] and len(result["checks"]) == 10


def test_sensor_that_was_not_switched_off(r7, site):
    here = site()
    here.unplug = lambda: None
    code, result = here.run(r7, here.script(), "--patience", "1")
    assert code == 1 and "一直收到新的訊息" in result["problem"] and not result["complete"]


def test_short_loss_is_not_an_outage(r7, site):
    here = site()

    def brief():
        here.board.pause.set()
        time.sleep(0.9)
        here.board.pause.clear()

    here.unplug = brief
    code, result = here.run(r7, here.script())
    assert code == 1 and "只是短暫中斷" in result["problem"]


def test_sensor_without_power_loss_is_reported(r7, site):
    """操作者關閉了別的東西：控制板沒有重新開機。"""
    here = site()
    here.unplug = lambda: here.board.pause.set()
    ask = here.script()
    ask.left[5] = lambda: here.board.pause.clear() or ""
    code, result = here.run(r7, ask)
    assert code == 1 and failed(result) == [NAMES[5]]


@pytest.mark.parametrize(
    "payload, message",
    [
        (None, "沒有任何訊息"),
        ("23.5", "不是 LabControl 韌體的格式"),
        ("[", "不是 LabControl"),
    ],
)
def test_other_topics_are_refused(r7, capsys, payload, message):
    broker = RunningBroker()
    sensor = Sensor(broker.port)
    try:
        if payload:
            sensor.send(f"{TOPIC}/sensor", payload, retain=True)
        place = ["--address", f"{HOST}:{broker.port}", "--topic", TOPIC]
        assert r7.main(place, answers()) == 2
        assert message in capsys.readouterr().err
    finally:
        sensor.close()
        broker.stop()


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--address", "127.0.0.1:1"], "--topic"),
        (["--simulate", "--patience", "0"], "--patience"),
    ],
)
def test_unusable_arguments(r7, capsys, arguments, message):
    with pytest.raises(SystemExit):
        r7.main(arguments, answers())
    assert message in capsys.readouterr().err


def test_wildcard_topic_is_refused(r7, capsys):
    assert r7.main(["--address", f"{HOST}:1", "--topic", "lab/#"], answers()) == 2
    assert "萬用字元" in capsys.readouterr().err
