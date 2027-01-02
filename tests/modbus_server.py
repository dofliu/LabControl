"""Modbus 測試用的伺服器：真正的 pymodbus 伺服器，以及行為由測試指定的伺服器。都只在本機執行。"""

import asyncio
import contextlib
import socket
import struct
import threading

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

HOST = "127.0.0.1"


def _blocks(values, datatype):
    """{起始位址: 清單} → pymodbus 的設定。沒有列出的位址不存在。"""
    return [
        SimData(start, values=list(found), datatype=datatype)
        for start, found in sorted(values.items())
    ]


class RunningServer:
    """在另一個執行緒執行的 pymodbus 伺服器。``units`` 是 {站號: 四種資料}。"""

    def __init__(self, units, port=0):
        self.requests = []  # 收到的每個要求：(站號, 功能碼, 位址, 數量)
        self._devices = [
            SimDevice(
                id=unit,
                simdata=(
                    _blocks(data.get("coil", {0: [False]}), DataType.BITS),
                    _blocks(data.get("discrete", {0: [False]}), DataType.BITS),
                    _blocks(data.get("holding", {0: [0]}), DataType.REGISTERS),
                    _blocks(data.get("input", {0: [0]}), DataType.REGISTERS),
                ),
            )
            for unit, data in units.items()
        ]
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._run(self._start(port))

    def _seen(self, sending, pdu):
        if not sending:
            self.requests.append((pdu.dev_id, pdu.function_code, pdu.address, pdu.count))
        return pdu

    async def _start(self, port):
        self._server = ModbusTcpServer(self._devices, address=(HOST, port), trace_pdu=self._seen)
        await self._server.serve_forever(background=True)
        self.port = self._server.transport.sockets[0].getsockname()[1]

    def _run(self, work):
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(10)

    def stop(self):
        if self._thread.is_alive():
            with contextlib.suppress(Exception):
                self._run(self._server.shutdown())
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)


def reply(number, unit, pdu):
    return struct.pack(">HHHB", number, 0, len(pdu) + 1, unit) + pdu


def registers(function, *values):
    return struct.pack(f">BB{len(values)}H", function, 2 * len(values), *values)


class ScriptedServer:
    """每收到一個要求就呼叫 ``answer(連線, 第幾個, 編號, 站號, 功能碼, 位址, 數量)``。

    依序處理，和單執行緒的裝置相同。``answer`` 傳回 False 時關閉連線。
    """

    def __init__(self, answer):
        self._answer = answer
        self._listener = socket.create_server((HOST, 0))
        self.port = self._listener.getsockname()[1]
        self.connections = 0
        self._open = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        with contextlib.suppress(OSError):
            while True:
                connection, _ = self._listener.accept()
                self.connections += 1
                self._open.append(connection)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        count = 0
        with contextlib.suppress(OSError), connection, connection.makefile("rb") as stream:
            while len(request := stream.read(12)) == 12:
                number, protocol, length, unit, *pdu = struct.unpack(">HHHBBHH", request)
                assert (protocol, length) == (0, 6)
                count += 1
                if self._answer(connection, count, number, unit, *pdu) is False:
                    connection.shutdown(socket.SHUT_RDWR)
                    return

    def stop(self):
        with contextlib.suppress(OSError):  # 否則等待中的 accept 仍會接受下一個連線
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        for connection in self._open:
            connection.close()
