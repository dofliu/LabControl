"""接在本機網路上的模擬韌體，供 ``test_network.py`` 使用；可以遺失、重複、延遲、合併與分段資料。

它不是 ESP32 的韌體，只用來確認電腦端；韌體的測試在 ``test_wireless_firmware.py``。
"""

import heapq
import itertools
import random
import select
import socket
import threading
import time

from labcontrol.io.authentication import Key
from labcontrol.io.protocol import Decoder
from labcontrol.io.simulated_firmware import SimulatedFirmware

TEXT = "test-only-key-0123456789"  # 只用於測試


class NetworkBoard:
    """``kind`` 是 ``tcp`` 或 ``udp``。

    ``weather`` 把一段資料換成（延遲秒數、資料）的清單，兩個方向都使用。
    """

    def __init__(self, kind, *, key=TEXT, family=socket.AF_INET, weather=None, **options):
        self.kind, self.family = kind, family
        self.firmware = SimulatedFirmware(key=key and Key(key), **options)
        self.mute = False  # 收得到資料，但不回應
        self.deaf = False  # 不讀取資料，緩衝區會滿
        self.weather = weather or (lambda data: [(0.0, data)])
        self.history = []  # 每次處理資料之後的輸出
        self.received = []
        self._peers = {}  # TCP 的連線與各自的解碼狀態
        self._queue, self._order = [], itertools.count()
        self._server = self._listen(0)
        self.port = self._server.getsockname()[1]
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def address(self):
        host = self._server.getsockname()[0]
        return f"[{host}]:{self.port}" if self.family == socket.AF_INET6 else f"{host}:{self.port}"

    def _listen(self, port):
        stream = self.kind == "tcp"
        server = socket.socket(self.family, socket.SOCK_STREAM if stream else socket.SOCK_DGRAM)
        if stream:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        server.bind(("::1" if self.family == socket.AF_INET6 else "127.0.0.1", port))
        if stream:
            server.listen()
        return server

    def _run(self):
        while not self._done.is_set():
            self.firmware.poll()
            self._deliver()
            sockets = [] if self.deaf else [self._server, *self._peers]
            if not sockets:
                time.sleep(0.002)
                continue
            for ready in select.select(sockets, [], [], 0.002)[0]:
                if self.kind == "udp":
                    data, peer = ready.recvfrom(65535)
                elif ready is self._server:
                    self._peers[ready.accept()[0]] = Decoder(sealed=True)
                    continue
                else:
                    peer = ready
                    try:
                        data = ready.recv(4096)
                    except ConnectionError:
                        data = b""
                    if not data:
                        del self._peers[ready]
                        ready.close()
                        continue
                self._plan(data, peer, incoming=True)

    def _plan(self, data, peer, *, incoming):
        for delay, part in self.weather(data):
            entry = (time.monotonic() + delay, next(self._order), part, peer, incoming)
            heapq.heappush(self._queue, entry)

    def _deliver(self):
        while self._queue and self._queue[0][0] <= time.monotonic():
            _, _, data, peer, incoming = heapq.heappop(self._queue)
            if incoming:
                self.received.append(data)
                # 每個連線或資料包分開解碼，否則不同來源的片段會接在一起。
                stream = self.kind == "tcp"
                self.firmware._decoder = (
                    self._peers.get(peer, Decoder(sealed=True)) if stream else Decoder(sealed=True)
                )
                reply = self.firmware.receive(data)
                self.history.append(dict(self.firmware.outputs))
                if reply and not self.mute:
                    self._plan(reply, peer, incoming=False)
            elif self.kind == "udp":
                self._server.sendto(data, peer)
            elif peer in self._peers:
                try:
                    peer.sendall(data)
                except ConnectionError:
                    pass

    def unplug(self):
        """程式結束：關閉全部的 socket。"""
        if not self._done.is_set():
            self._done.set()
            self._thread.join()
            for each in (self._server, *self._peers):
                each.close()


def storm(seed, *, loss=0.0, repeat=0.0, delay=0.0):
    """隨機遺失、重複與延遲；延遲不同時順序會改變。"""
    source = random.Random(seed)

    def weather(data):
        if source.random() < loss:
            return []
        copies = 2 if source.random() < repeat else 1
        return [(source.random() * delay, data) for _ in range(copies)]

    return weather
