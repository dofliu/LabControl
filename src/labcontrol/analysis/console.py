"""主控台：在獨立的程序執行使用者的 Python 程式，程式卡住或當掉時不影響本軟體。

和子程序的通訊不使用 pickle：訊息是 JSON，變數是工作區檔的格式。這裡的方法都不等待子程序，
結果由 ``take`` 取得。獨立程序不是安全隔離：程式碼的權限和本軟體相同，因此只能執行使用者要求
執行的內容。
"""

from __future__ import annotations

import codecs
import contextlib
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from labcontrol.analysis.workspace import Variable, Workspace
from labcontrol.analysis.workspacefile import dump_workspace, parse_workspace
from labcontrol.core.errors import LabControlError

if TYPE_CHECKING:
    from labcontrol.analysis.namedsystem import NamedSystem

_HEAD = struct.Struct(">IQ")  # JSON 與附加資料的長度
_MAX_MESSAGE = 2**28
_MAX_WAITING = 1_000_000  # 尚未取走的輸出字數；超過時子程序會停下來等待
# 每一次 print 都是很短的訊息；連續處理會一直占用直譯器鎖，介面與緊急停止因此停頓約 0.4 秒。
# 每處理一批就稍停，讓訊息累積在管道中，停頓降到約 0.01 秒（量測見 docs/TESTING.md）。
_BATCH = 500
_REST_SECONDS = 0.005
_CLOSE_SECONDS = 3.0
# 以附加的方式加入路徑，套件的檔案才不會蓋過標準函式庫。
_START = (
    "import sys; p = sys.argv.pop(); p in sys.path or sys.path.append(p); "
    "from labcontrol.analysis.console_worker import main; main()"
)


class ConsoleError(LabControlError):
    """主控台目前不能執行要求的動作。"""


@dataclass(frozen=True)
class Failure:
    """工作失敗的說明。``line`` 是使用者程式的行號，無法判斷時為 None。"""

    reason: str
    fix: str
    line: int | None = None
    traceback: str = ""


@dataclass(frozen=True)
class NamedValue:
    """主控台中可以送回工作區的變數，``kind`` 是給人看的型別。"""

    name: str
    kind: str


@dataclass(frozen=True)
class Output:
    """程式輸出的文字；``error`` 表示來自標準錯誤。"""

    text: str
    error: bool = False


@dataclass(frozen=True)
class Finished:
    """一項工作結束，不論成功與否；``task`` 是開始時取得的編號。

    ``failure`` 與 ``interrupted`` 都沒有時才是成功。``variables`` 是 ``fetch`` 取得的變數。
    """

    task: int
    failure: Failure | None
    interrupted: bool
    seconds: float
    names: tuple[NamedValue, ...]
    variables: tuple[Variable | NamedSystem, ...] = ()


@dataclass(frozen=True)
class Ended:
    """子程序已經結束，主控台中的變數都不存在了。``failure`` 為 None 表示由本軟體要求結束。"""

    failure: Failure | None


Event = Output | Finished | Ended


class Console:
    """一個執行中的主控台。重新啟動時建立新的物件。"""

    def __init__(self, folder: str | os.PathLike[str] | None = None) -> None:
        """``folder`` 是程式的工作資料夾，省略時和本軟體相同。"""
        root = str(Path(__file__).resolve().parents[2])
        try:
            self._process = subprocess.Popen(
                # -P：不由目前的資料夾載入模組，資料旁邊的同名檔案才不會被執行。
                [sys.executable, "-P", "-X", "faulthandler", "-c", _START, root],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=folder,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise ConsoleError(
                f"無法啟動主控台的程序：{error}", fix="確認工作資料夾存在，且 Python 可以執行"
            ) from error
        self._changed = threading.Condition()
        self._events: deque[Event] = deque()
        self._waiting = 0
        self._task: int | None = None
        self._count = 0
        self._names: tuple[NamedValue, ...] = ()
        self._stopping = False
        self._ended = False
        self._requests: queue.SimpleQueue[
            tuple[dict[str, Any], tuple[Variable | NamedSystem, ...]] | None
        ] = queue.SimpleQueue()
        self._stray = self._thread(self._read_stray, "主控台的其他輸出")
        self._thread(self._read, "主控台的回應")
        self._thread(self._write, "主控台的要求")

    @staticmethod
    def _thread(action: Any, name: str) -> threading.Thread:
        thread = threading.Thread(target=action, name=f"LabControl {name}", daemon=True)
        thread.start()
        return thread

    @property
    def busy(self) -> bool:
        """是否有尚未結束的工作。"""
        with self._changed:
            return self._task is not None

    @property
    def ended(self) -> bool:
        with self._changed:
            return self._ended or self._stopping

    def run(self, code: str) -> int:
        """執行輸入的程式；最後一行是運算式時顯示它的值。"""
        return self._start({"type": "run", "code": code})

    def run_script(self, path: str | os.PathLike[str]) -> int:
        """在主控台中執行腳本檔，執行期間的工作資料夾是腳本所在的資料夾。"""
        return self._start({"type": "script", "path": str(Path(path).resolve())})

    def send(self, variables: Iterable[Variable | NamedSystem]) -> int:
        """把變數與系統送到主控台，取代同名的變數；系統在其中是 ``LinearSystem``。"""
        return self._start({"type": "send"}, tuple(variables))

    def fetch(self, names: Iterable[str]) -> int:
        """取得主控台的變數；其中一個不能轉換時全部不取得。不會改變工作區。"""
        return self._start({"type": "fetch", "names": list(names)})

    def _start(
        self, request: dict[str, Any], variables: tuple[Variable | NamedSystem, ...] = ()
    ) -> int:
        with self._changed:
            if self._ended or self._stopping:
                raise ConsoleError("主控台已經結束", fix="重新啟動主控台")
            if self._task is not None:
                raise ConsoleError("主控台正在執行其他工作", fix="等待完成，或先中斷")
            self._count += 1
            self._task = self._count
            self._requests.put((request | {"task": self._task}, variables))
            return self._task

    def interrupt(self) -> None:
        """要求執行中的程式停止，變數仍會保留。

        程式可以不理會，長時間的單一計算（例如一次分解很大的矩陣）也要等它結束；此時使用 ``kill``。
        """
        with self._changed:
            if self._task is not None:
                self._requests.put(({"type": "interrupt", "task": self._task}, ()))

    def close(self) -> None:
        """要求結束，讓程式寫完已開啟的檔案；沒有在時限內結束時強制結束。"""
        with self._changed:
            if self._stopping or self._ended:
                return
            self._stop()
            self._requests.put(None)
        timer = threading.Timer(_CLOSE_SECONDS, self._process.kill)
        timer.daemon = True
        timer.start()

    def kill(self) -> None:
        """立即強制結束，主控台中的變數都會遺失。"""
        with self._changed:
            self._stop()
            self._requests.put(None)
        self._process.kill()

    def _stop(self) -> None:
        self._stopping = True
        self._changed.notify_all()  # 不再等待輸出被取走

    def take(self, timeout: float = 0.0) -> list[Event]:
        """取出目前的全部事件，依發生的順序；``timeout`` 是沒有事件時最多等待的秒數。"""
        with self._changed:
            if not self._events and timeout > 0:
                self._changed.wait_for(lambda: self._events, timeout)
            events: list[Event] = []
            for error, group in groupby(
                self._events, lambda e: e.error if isinstance(e, Output) else None
            ):
                if error is None:
                    events.extend(group)
                else:
                    events.append(Output("".join(e.text for e in group), error))
            self._events.clear()
            self._waiting = 0
            self._changed.notify_all()
            return events

    # 以下在背景執行緒執行

    def _output(self, text: str, error: bool) -> None:
        with self._changed:
            self._changed.wait_for(lambda: self._stopping or self._waiting < _MAX_WAITING)
            if text and not self._stopping:
                self._events.append(Output(text, error))
                self._waiting += len(text)
                self._changed.notify_all()

    def _write(self) -> None:
        stream = self._process.stdin
        try:
            while (item := self._requests.get()) is not None:
                request, variables = item
                try:
                    data = dump_workspace(Workspace(variables)) if variables else b""
                except LabControlError as error:
                    failure = Failure(error.reason, error.fix)
                    self._finish(request["task"], failure, names=self._names)
                    continue
                write_message(stream, request, data)
            stream.close()
        except OSError:  # 子程序已經結束，由 _read 回報
            with contextlib.suppress(OSError):  # 尚未送出的內容；不處理時會在回收時再次出錯
                stream.close()

    def _read(self) -> None:
        broken = False
        count = 0
        try:
            while (message := read_message(self._process.stdout)) is not None:
                self._receive(*message)
                count += 1
                if count % _BATCH == 0:
                    time.sleep(_REST_SECONDS)
        except Exception:  # 使用者的程式可能寫入通訊用的管道
            broken = True
            self._process.kill()
        try:
            code = self._process.wait(_CLOSE_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            code = self._process.wait()
        self._stray.join(1.0)  # 當掉的原因；使用者另外啟動的程式可能一直占用，因此不無限等待
        with self._changed:
            failure = None
            if not self._stopping:
                cause = "通訊的內容不正確" if broken else _exit_reason(code)
                failure = Failure(
                    f"主控台的程序意外結束：{cause}",
                    "重新啟動主控台；其中的變數已經遺失，工作區不受影響",
                )
            self._ended, self._task = True, None
            self._events.append(Ended(failure))
            self._requests.put(None)
            self._changed.notify_all()

    def _receive(self, message: dict[str, Any], data: bytes) -> None:
        if message["type"] == "output":
            self._output(message["text"], message["error"])
            return
        failure = message["failure"]
        self._finish(
            message["task"],
            None if failure is None else Failure(**failure),
            message["interrupted"],
            message["seconds"],
            tuple(NamedValue(*pair) for pair in message["names"]),
            tuple(parse_workspace(data)) if data else (),
        )

    def _finish(
        self,
        task: int,
        failure: Failure | None,
        interrupted: bool = False,
        seconds: float = 0.0,
        names: tuple[NamedValue, ...] = (),
        variables: tuple[Variable | NamedSystem, ...] = (),
    ) -> None:
        with self._changed:
            self._task, self._names = None, names
            self._events.append(Finished(task, failure, interrupted, seconds, names, variables))
            self._changed.notify_all()

    def _read_stray(self) -> None:
        """不經過 ``print`` 的輸出，例如 C 函式庫或另外啟動的程式。"""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        stream = self._process.stderr
        while data := stream.read1(65536):
            self._output(decoder.decode(data), True)
        self._output(decoder.decode(b"", True), True)


def _exit_reason(code: int) -> str:
    if code < 0:
        return f"收到作業系統的訊號 {-code}，可能是當掉或記憶體不足"
    return f"結束代碼 {code}"


def write_message(stream: BinaryIO, message: dict[str, Any], data: bytes = b"") -> None:
    stream.write(pack_message(message, len(data)))
    stream.write(data)
    stream.flush()


def pack_message(message: dict[str, Any], size: int) -> bytes:
    """訊息的開頭，之後接著 ``size`` 個位元組的附加資料。"""
    text = json.dumps(message).encode("ascii")
    return _HEAD.pack(len(text), size) + text


def read_message(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """讀取一則訊息；管道在兩則訊息之間關閉時回傳 None。"""
    head = stream.read(_HEAD.size)
    if not head:
        return None
    if len(head) != _HEAD.size:
        raise ValueError("訊息不完整")
    length, size = _HEAD.unpack(head)
    if length > _MAX_MESSAGE:
        raise ValueError("訊息太長")
    text, data = stream.read(length), stream.read(size) if size else b""
    if len(text) != length or len(data) != size:
        raise ValueError("訊息不完整")
    return json.loads(text), data
