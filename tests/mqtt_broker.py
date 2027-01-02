"""MQTT 測試用的代理伺服器、送出資料的感測器，以及可以中斷的轉送。全部在本機執行。"""

import asyncio
import contextlib
import socket
import subprocess
import threading
import time

from amqtt.broker import Broker
from paho.mqtt.client import Client
from paho.mqtt.enums import CallbackAPIVersion

HOST = "127.0.0.1"
USER, PASSWORD = "tester", "test-only-password"


def free_port():
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


class RunningBroker:
    """在另一個執行緒執行的代理伺服器。``plugins`` 與 ``listener`` 是 amqtt 的設定。"""

    def __init__(self, plugins=None, port=None, **listener):
        self.port = port or free_port()
        default = {"type": "tcp", "bind": f"{HOST}:{self.port}", **listener}
        plugins = plugins or {
            "amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}
        }
        self._config = {"listeners": {"default": default}, "plugins": plugins}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._run(self._start())

    async def _start(self):
        self._broker = Broker(self._config)
        await self._broker.start()

    def _run(self, work):
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(20)

    def stop(self):
        if self._thread.is_alive():
            with contextlib.suppress(Exception):
                self._run(self._broker.shutdown())
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)


class RunningMosquitto:
    """以另一個程序執行的 Mosquitto，只接受本機的連線。"""

    def __init__(self, port=None):
        self.port = port or free_port()
        self._process = subprocess.Popen(
            ["mosquitto", "-p", str(self.port)], stderr=subprocess.DEVNULL
        )
        deadline = time.monotonic() + 10
        while True:
            try:
                socket.create_connection((HOST, self.port), 1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "Mosquitto 沒有啟動"
                time.sleep(0.05)

    def stop(self):
        self._process.terminate()
        self._process.wait(10)


class Sensor:
    """送出資料的裝置；``repeat`` 在背景定期送出，直到 ``quiet``。"""

    def __init__(self, port, username=None, password=None):
        self._client = Client(CallbackAPIVersion.VERSION2)
        if username:
            self._client.username_pw_set(username, password)
        ready = threading.Event()
        self._client.on_connect = lambda *_: ready.set()
        self._client.connect(HOST, port)
        self._client.loop_start()
        assert ready.wait(10)
        self._jobs = []

    def send(self, topic, payload, retain=False):
        self._client.publish(topic, payload, qos=1, retain=retain).wait_for_publish(10)

    def repeat(self, topic, payload, every=0.05):
        """``payload`` 可以是函式，每次送出時呼叫。"""
        stop = threading.Event()

        def run():
            while not stop.is_set():
                self._client.publish(topic, payload() if callable(payload) else payload)
                stop.wait(every)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self._jobs.append((stop, thread))

    def quiet(self):
        for stop, thread in self._jobs:
            stop.set()
            thread.join(5)
        self._jobs.clear()

    def close(self):
        self.quiet()
        self._client.disconnect()
        self._client.loop_stop()


class Relay:
    """轉送到代理伺服器的連線。``stall`` 之後兩個方向都不再轉送，但連線沒有關閉。"""

    def __init__(self, port):
        self._target = port
        self._stalled = threading.Event()
        self._sockets = []
        self._server = socket.create_server((HOST, 0))
        self.port = self._server.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        with contextlib.suppress(OSError):
            while True:
                near, _ = self._server.accept()
                far = socket.create_connection((HOST, self._target))
                self._sockets += [near, far]
                for pair in ((near, far), (far, near)):
                    threading.Thread(target=self._copy, args=pair, daemon=True).start()

    def _copy(self, source, target):
        with contextlib.suppress(OSError):
            while data := source.recv(4096):
                while self._stalled.is_set():
                    time.sleep(0.01)
                target.sendall(data)

    def stall(self):
        self._stalled.set()

    def resume(self):
        self._stalled.clear()

    def close(self):
        self._stalled.clear()
        for item in (self._server, *self._sockets):
            with contextlib.suppress(OSError):
                item.shutdown(socket.SHUT_RDWR)  # 只關閉時，正在等待的執行緒不會結束
            item.close()
