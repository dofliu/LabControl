"""實機測試程式 R1 與 R5 經由 MQTT 執行：本機的代理伺服器，和在電腦上編譯的 ESP32 韌體。

沒有經過無線網路，也沒有使用任何實際的控制板。停止代理伺服器是真的停止再重新啟動。
"""

import itertools
import json
import shutil
import threading

import pytest

pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import HOST, PASSWORD, USER, RunningBroker, RunningMosquitto, free_port
from network_board import TEXT
from test_firmware import libraries  # noqa: F401
from test_hw_check import (  # noqa: F401
    FAST,
    NAMES,
    R5_NAMES,
    RESISTORS,
    answers,
    data_of,
    failed,
    no_watchdog,
    r1,
    r5,
    saved,
)
from test_mqtt_board import Board

from labcontrol.io import mqtt_board

TOPIC = "lab/board1"
BROKERS = {"amqtt": RunningBroker, "mosquitto": RunningMosquitto}


@pytest.fixture(params=BROKERS)
def kind(request):
    if request.param == "mosquitto" and shutil.which("mosquitto") is None:
        pytest.skip("沒有安裝 mosquitto，只以 amqtt 測試")
    return request.param


class Wired(Board):
    """接好分壓電路的控制板；``levels`` 是每次處理網路之前的輸出。"""

    def __init__(self, library, port, **options):
        self.levels = []
        super().__init__(library, port, **options)

    def _run(self):
        original = self.firmware._set_inputs

        def wired():
            level = self.firmware.outputs.get("DO27")
            self.levels.append(level)
            self.firmware.inputs["AI34"] = 1.65 if level else 0.0
            original()

        self.firmware._set_inputs = wired
        super()._run()


class Site:
    """一個代理伺服器與一塊控制板。重新連線的計時加快 10 倍，看門狗不受影響。"""

    def __init__(self, library, make, **options):
        self._make, self.port = make, free_port()
        self.broker = make(port=self.port)
        self.board = Wired(library, self.port, pace=10, **options).ready()

    def consent(self, action):
        threading.Timer(0.5, action).start()
        return "ON"

    def stop_broker(self):
        self.broker.stop()

    def start_broker(self):
        self.broker = self._make(port=self.port)
        return ""

    def leave(self):  # 控制板的網路中斷，代理伺服器仍在執行
        self.board.pause.set()

    def rejoin(self):
        self.board.pause.clear()
        return ""

    def run(self, program, ask, *arguments):
        place = ["--address", f"{HOST}:{self.port}", "--mqtt", TOPIC]
        code = program.main([*place, *arguments], ask)
        # 等這次的處理完成；否則最後一個命令可能已經生效，但還沒有記下。
        self.board.levels.append(self.board.outputs.get("DO27"))
        return code, saved(program)[1]

    def finish(self):
        self.board.stop()
        self.broker.stop()


@pytest.fixture
def site(libraries, monkeypatch):  # noqa: F811
    for name in ("KEY", "PASSWORD"):
        monkeypatch.delenv(f"LABCONTROL_MQTT_BOARD_{name}", raising=False)
    replies = {"控制板的金鑰": TEXT, "代理伺服器的密碼": PASSWORD}
    monkeypatch.setattr("getpass.getpass", lambda prompt: replies[prompt.split("（")[0]])
    made = []

    def make(broker="amqtt", library=libraries["ESP32"], make=None, **options):
        made.append(Site(library, make or BROKERS[broker], **options))
        return made[-1]

    yield make
    for each in made:
        each.finish()


def segments(levels):
    return [bool(level) for level, _ in itertools.groupby(levels, key=bool)]


def private(result, *words):
    text = json.dumps(result, ensure_ascii=False)
    return not any(word in text for word in (HOST, TOPIC, TEXT, *words))


def test_r1(r1, site, kind, capsys):  # noqa: F811
    here = site(kind)
    code, result = here.run(r1, answers("測試用", "", "", "ON"), *FAST)
    assert failed(result) == [] and code == 0
    assert [check["name"] for check in result["checks"]] == NAMES
    assert result["driver"] == "labcontrol.mqtt_board" and result["board"] == "ESP32，韌體 0.7.0"
    assert result["versions"]["paho-mqtt"] and private(result)
    assert here.board.outputs == {"DO27": False}
    assert TEXT not in "".join(capsys.readouterr())


def test_r1_with_an_account(r1, site, tmp_path, capsys):  # noqa: F811
    from pwdlib.hashers.argon2 import Argon2Hasher

    accounts = tmp_path / "accounts"
    accounts.write_text(f"{USER}:{Argon2Hasher().hash(PASSWORD)}\n")
    plugins = {"amqtt.plugins.authentication.FileAuthPlugin": {"password_file": str(accounts)}}
    here = site(make=lambda port: RunningBroker(plugins, port=port), user=USER, password=PASSWORD)
    code, result = here.run(r1, answers("", "", "", "ON"), *FAST, "--user", USER)
    assert code == 0 and private(result, PASSWORD)
    del result["tester"]  # 欄位的名稱和測試用的帳號相同
    assert private(result, USER)
    assert PASSWORD not in "".join(capsys.readouterr())


def test_r5_stopping_the_broker(r5, site, kind):  # noqa: F811
    here = site(kind)
    ask = answers("", "", "", lambda: here.consent(here.stop_broker), "", here.start_broker, "ON")
    code, result = here.run(r5, ask, *RESISTORS, "--stop-broker", "--patience", "15")
    assert result["problem"] is None and failed(result) == [] and code == 0 and ask.left == []
    assert [check["name"] for check in result["checks"]] == R5_NAMES
    assert result["interrupted"] == "broker" and private(result)
    found = data_of(result, R5_NAMES[3])  # 由中斷前的連線代碼讀取，不是重新連線之後
    assert found["source"] == "reading" and found["volts"] == [0.0] * 10
    assert segments(here.board.levels) == [False, True, False, True, False]


def test_r5_losing_the_network(r5, site):  # noqa: F811
    here = site()
    ask = answers("", "", "", lambda: here.consent(here.leave), "", here.rejoin, "ON")
    code, result = here.run(r5, ask, *RESISTORS, "--patience", "15")
    assert failed(result) == [] and code == 0 and result["interrupted"] == "network"
    assert 1.0 <= data_of(result, R5_NAMES[2])["elapsed"] <= 1.5  # 沒有回應，不是連線被關閉
    assert data_of(result, R5_NAMES[3])["source"] == "reading"
    assert segments(here.board.levels) == [False, True, False, True, False]


def test_r5_finds_a_board_that_stays_high(r5, site, no_watchdog, capsys):  # noqa: F811
    """代理伺服器停止後仍是高電位；接續先前的連線讀取時不可使它回到安全值。"""
    here = site(library=no_watchdog)
    ask = answers("", "", "", lambda: here.consent(here.stop_broker), "", here.start_broker)
    code, result = here.run(r5, ask, *RESISTORS, "--stop-broker", "--patience", "15")
    assert code == 1 and failed(result) == [R5_NAMES[3]] and len(result["checks"]) == 4
    assert data_of(result, R5_NAMES[3])["volts"] == pytest.approx([1.65] * 10)
    assert "立即切斷控制板的電源" in capsys.readouterr().out


def test_r5_broker_that_restarts_by_itself(r5, site):  # noqa: F811
    """作業系統立即重新啟動代理伺服器時，不算停止。"""
    here = site()

    def restart():
        here.stop_broker()
        here.start_broker()

    ask = answers("", "", "", lambda: here.consent(restart))
    code, result = here.run(r5, ask, *RESISTORS, "--stop-broker")
    assert code == 1 and "由作業系統自動重新啟動" in result["problem"] and private(result)


def test_r5_broker_that_never_stops_or_returns(r5, site):  # noqa: F811
    here = site()
    arguments = [*RESISTORS, "--stop-broker", "--patience", "1"]
    code, result = here.run(r5, answers("", "", "", "ON"), *arguments)
    assert code == 1 and "1 秒內沒有發現代理伺服器停止" in result["problem"]
    next(r5.RESULTS.iterdir()).unlink()
    ask = answers("", "", "", lambda: here.consent(here.stop_broker), "LOW", "")
    code, result = here.run(r5, ask, *arguments)
    assert code == 1 and "1 秒內無法重新連線" in result["problem"] and private(result)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--mqtt", "lab/#"], "不合規定"),
        (["--mqtt", "lab/other"], "主題「lab/other」的控制板"),
    ],
)
def test_wrong_topic(r1, site, monkeypatch, capsys, arguments, message):  # noqa: F811
    monkeypatch.setattr(mqtt_board, "CONNECT_TIMEOUT", 0.5)
    here = site()
    assert r1.main(["--address", f"{HOST}:{here.port}", *arguments, *FAST], answers()) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("host", ["10.1.2.3:1883", "mqtt", "a"])
@pytest.mark.parametrize("topic", ["lab/board1", "a", "1"])
def test_places_are_removed_from_results(r5, host, topic):  # noqa: F811
    """只移除位址與主題，不可改到其他文字的一部分。"""
    import hw_common

    class Device:
        name = f"ESP32（{host} 的 {topic}）"

        class welcome:
            board = "ESP32"

    short = host.split(":")[0]
    found = {
        "driver": "labcontrol.mqtt_board",
        "started": "2027-01-02T17:30:00+08:00",
        "detail": "約 1 秒，paho-mqtt",
        "problem": [
            f"裝置「ESP32（{host} 的 {topic}）」中斷",
            f"「{host}」拒絕連線",
            f"找不到主機「{short}」",
            f"主題「{topic}」的控制板",
            f"不允許訂閱主題「{topic}/reply/12ab」",
        ],
    }
    expected = {
        **found,
        "problem": [
            "裝置「ESP32（…）」中斷",
            "「…」拒絕連線",
            "找不到主機「…」",
            "主題「…」的控制板",
            "不允許訂閱主題「…」",
        ],
    }
    assert hw_common.without_place(found, Device()) == expected
