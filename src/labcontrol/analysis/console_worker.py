"""主控台的子程序：執行使用者的程式，由 ``analysis/console.py`` 啟動。

主執行緒依序處理工作；另一個執行緒接收要求，因此程式執行中也能中斷。
"""

from __future__ import annotations

import ast
import io
import linecache
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import CodeType, ModuleType, TracebackType
from typing import Any, BinaryIO

import numpy as np

from labcontrol.analysis.console import Failure, pack_message, read_message
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.analysis.workspacefile import dump_workspace, parse_workspace
from labcontrol.core.errors import LabControlError

_CHUNK = 65536  # 每則訊息最多的字數，中斷時才不必等待很長的輸出
_MAX_TRACEBACK = 20_000
_EXIT_SECONDS = 1.0
_PRELOADED = {"np": np, "Variable": Variable}


class Channel:
    """寫入訊息。中斷不會發生在一則訊息的中間，否則之後的內容都無法解讀。"""

    def __init__(self, descriptor: int) -> None:
        self._descriptor = descriptor
        self._lock = threading.Lock()
        self._owner: int | None = None
        self._late: list[bytes] = []
        self.sending = False  # 主執行緒正在寫入
        self.interrupted = False  # 寫入期間收到中斷

    def send(self, message: dict[str, Any], data: bytes = b"") -> None:
        frame = pack_message(message, len(data)) + data
        if self._owner == threading.get_ident():  # 寫入途中釋放物件，而它的 __del__ 又輸出文字
            self._late.append(frame)
            return
        main = threading.current_thread() is threading.main_thread()
        if main:
            self.sending = True
        try:
            with self._lock:
                self._owner = threading.get_ident()
                try:
                    self._late.append(frame)
                    while self._late:
                        self._write(self._late.pop(0))
                finally:
                    self._owner = None
        finally:
            if main:
                self.sending = False
                if self.interrupted:
                    self.interrupted = False
                    raise KeyboardInterrupt

    def _write(self, frame: bytes) -> None:
        rest = memoryview(frame)
        while rest:
            rest = rest[os.write(self._descriptor, rest[:_CHUNK]) :]


class _OutputStream(io.TextIOBase):
    """取代 ``sys.stdout`` 與 ``sys.stderr``。"""

    encoding = "utf-8"
    errors = "backslashreplace"

    def __init__(self, channel: Channel, error: bool) -> None:
        self._channel = channel
        self._error = error

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() 的參數必須是 str，不是 {type(text).__name__}")
        safe = text.encode("utf-8", "backslashreplace").decode("utf-8")
        for start in range(0, len(safe), _CHUNK):
            part = safe[start : start + _CHUNK]
            self._channel.send({"type": "output", "text": part, "error": self._error})
        return len(text)

    def close(self) -> None:
        """程式不可關閉主控台的輸出。"""


class _NoInput(io.TextIOBase):
    """取代 ``sys.stdin``；說明為什麼不能使用 ``input``。"""

    def readable(self) -> bool:
        return True

    def readline(self, size: int = -1) -> str:
        raise WorkspaceError("主控台不支援 input()", fix="把數值直接寫在程式中，或由工作區送入")

    read = readline

    def close(self) -> None:
        """``exit()`` 會關閉輸入，之後仍要能繼續使用。"""


class Worker:
    def __init__(self, requests: BinaryIO, channel: Channel) -> None:
        self._requests = requests
        self._channel = channel
        self._tasks: queue.SimpleQueue[tuple[dict[str, Any], bytes] | None] = queue.SimpleQueue()
        self._running: int | None = None  # 正在執行使用者程式的工作
        self._interrupt: int | None = None  # 要中斷的工作
        self._pid = os.getpid()
        self._inputs = 0
        self._files: set[str] = set()  # 使用者程式的檔名，用來找出錯誤的行號
        # 使用真正的 __main__ 模組，dataclass、pickle 與 multiprocessing 才能正常使用。
        self._module = ModuleType("__main__")
        self._names = self._module.__dict__
        self._names.update(_PRELOADED)

    def serve(self) -> None:
        sys.modules["__main__"] = self._module
        signal.signal(signal.SIGINT, self._on_signal)  # 第一項工作開始之前就可能收到中斷
        threading.Thread(target=self._receive, name="接收要求", daemon=True).start()
        while (task := self._tasks.get()) is not None:
            self._handle(*task)

    def _receive(self) -> None:
        try:
            while (item := read_message(self._requests)) is not None:
                if item[0]["type"] == "interrupt":
                    self._interrupt = item[0]["task"]
                    _signal_main_thread()
                else:
                    self._tasks.put(item)
        finally:  # 本軟體已經關閉或當掉，不可留下仍在執行的程式
            self._tasks.put(None)
            time.sleep(_EXIT_SECONDS)
            os._exit(1)

    def _on_signal(self, *_: Any) -> None:
        # 訊號可能在程式剛好結束後才到，或來自終端機；都不可影響其他工作。
        if self._running is None or self._interrupt != self._running:
            return
        self._interrupt = None
        if self._channel.sending:
            self._channel.interrupted = True
        else:
            raise KeyboardInterrupt

    def _handle(self, request: dict[str, Any], data: bytes) -> None:
        task = request["task"]
        actions: dict[str, Callable[[], bytes]] = {
            "run": lambda: self._run(task, request["code"]),
            "script": lambda: self._script(task, Path(request["path"])),
            "send": lambda: self._store(data),
            "fetch": lambda: self._fetch(request["names"]),
        }
        failure, interrupted, result = None, False, b""
        start = time.perf_counter()
        try:
            result = actions[request["type"]]()
        except KeyboardInterrupt:
            interrupted = True
        except BaseException as error:
            if not (isinstance(error, SystemExit) and error.code in (None, 0)):
                failure = self._explain(error)
        seconds = time.perf_counter() - start
        if os.getpid() != self._pid:  # 程式呼叫 os.fork 產生的程序，不可和原本的一起回應
            os._exit(0 if failure is None else 1)
        self._channel.send(
            {
                "type": "finished",
                "task": task,
                "failure": None if failure is None else asdict(failure),
                "interrupted": interrupted,
                "seconds": seconds,
                "names": self._listed(),
            },
            result,
        )

    def _run(self, task: int, code: str) -> bytes:
        self._inputs += 1
        name = f"<輸入 {self._inputs}>"
        self._files.add(name)
        # 錯誤的追蹤內容會由此取得原始碼。
        linecache.cache[name] = (len(code), None, code.splitlines(keepends=True), name)

        def action() -> None:
            tree = ast.parse(code, name)
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = compile(
                    ast.Expression(tree.body.pop().value), name, "eval", dont_inherit=True
                )
            body = compile(tree, name, "exec", dont_inherit=True)
            exec(body, self._names)
            if last is not None:
                sys.displayhook(eval(last, self._names))

        self._user_code(task, action)
        return b""

    def _script(self, task: int, path: Path) -> bytes:
        source = path.read_bytes()
        name = str(path)
        self._files.add(name)
        folder = str(path.parent)
        arguments, search, before = sys.argv, list(sys.path), os.getcwd()

        def action() -> None:
            # 由位元組編譯，才會依照檔案宣告的編碼。
            code: CodeType = compile(source, name, "exec", dont_inherit=True)
            exec(code, self._names)

        try:
            sys.argv = [name]
            sys.path.insert(0, folder)
            os.chdir(folder)
            self._names["__file__"] = name
            self._user_code(task, action)
        finally:
            self._names.pop("__file__", None)
            sys.argv, sys.path[:] = arguments, search
            os.chdir(before)
        return b""

    def _user_code(self, task: int, action: Callable[[], None]) -> None:
        signal.signal(signal.SIGINT, self._on_signal)  # 上一段程式可能改過
        try:
            self._running = task
            if self._interrupt == task:  # 在開始之前就要求中斷
                self._interrupt = None
                raise KeyboardInterrupt
            action()
        finally:
            self._running = None

    def _store(self, data: bytes) -> bytes:
        """系統在主控台中直接是 ``LinearSystem``，才能交給各種分析的函式。"""
        for item in parse_workspace(data) if data else ():
            self._names[item.name] = item if isinstance(item, Variable) else item.system
        return b""

    def _fetch(self, names: list[str]) -> bytes:
        variables = []
        for name in names:
            if name not in self._names:
                raise WorkspaceError(f"主控台沒有變數「{name}」", fix="確認名稱，或先執行程式")
            value = self._names[name]
            if isinstance(value, Variable):
                variables.append(replace(value, name=name))
            elif (system := _as_system(name, value)) is not None:
                variables.append(system)
            else:
                variables.append(Variable(name, value))
        return dump_workspace(Workspace(variables)) if variables else b""

    def _listed(self) -> list[tuple[str, str]]:
        """可以送回工作區的變數；只看型別，不轉換內容。"""
        return [
            (name, kind)
            for name, value in list(self._names.items())
            if isinstance(name, str)
            and not name.startswith("_")
            and (kind := _kind(value)) is not None
        ]

    def _explain(self, error: BaseException) -> Failure:
        frames = error.__traceback__
        here = _signal_main_thread.__code__.co_filename
        while frames is not None and frames.tb_frame.f_code.co_filename == here:
            frames = frames.tb_next
        line = self._line(frames)
        if line is None and isinstance(error, SyntaxError) and error.filename in self._files:
            line, frames = error.lineno, None  # 還沒開始執行，只有編譯的過程
        reason, fix = _reason(error)
        try:
            text = "".join(traceback.TracebackException(type(error), error, frames).format())
        except Exception:  # 使用者定義的例外也可能有錯
            text = type(error).__name__
        if len(text) > _MAX_TRACEBACK:
            half = _MAX_TRACEBACK // 2
            text = f"{text[:half]}\n……（省略 {len(text) - 2 * half} 字）……\n{text[-half:]}"
        return Failure(reason, fix, line, text)

    def _line(self, frames: TracebackType | None) -> int | None:
        """最後一個屬於使用者程式的位置；錯誤常發生在使用者呼叫的函式庫裡。"""
        line = None
        while frames is not None:
            if frames.tb_frame.f_code.co_filename in self._files:
                line = frames.tb_lineno
            frames = frames.tb_next
        return line


def _signal_main_thread() -> None:
    if sys.platform == "win32":
        signal.raise_signal(signal.SIGINT)  # Windows 的處理函式由主執行緒執行，也會喚醒 sleep
    else:
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


def _as_system(name: str, value: Any) -> Any:
    """``value`` 是線性系統時，加上名稱；不是時為 None。

    會載入 ``scipy.linalg``。還沒有載入時不可能有系統，因此不匯入，主控台才能很快啟動。
    """
    if "labcontrol.analysis.systems" not in sys.modules:
        return None
    from labcontrol.analysis.namedsystem import NamedSystem
    from labcontrol.analysis.systems import LinearSystem

    if isinstance(value, NamedSystem):
        return replace(value, name=name)
    return NamedSystem(name, value) if isinstance(value, LinearSystem) else None


def _kind(value: Any) -> str | None:
    if isinstance(value, Variable):
        return value.describe() + ("" if value.unit is None else f"，{value.unit}")
    if (system := _as_system("G", value)) is not None:
        return system.describe()
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind not in "biufc":
            return None
        size = "×".join(map(str, value.shape))
        return f"{value.dtype} {size}".strip()
    if isinstance(value, (bool, int, float, complex)):
        return type(value).__name__
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}，{len(value)} 項"
    return None


def _reason(error: BaseException) -> tuple[str, str]:
    """錯誤的中文說明與修正方式。"""
    if isinstance(error, LabControlError):
        return error.reason, error.fix
    try:
        message = str(error)[:500]
    except Exception:
        message = ""
    detail = f"{type(error).__name__}: {message}" if message else type(error).__name__
    match error:
        case SystemExit():
            return f"程式以 sys.exit 結束（{message or '沒有代碼'}）", "依程式輸出的內容檢查原因"
        case SyntaxError():
            return f"程式的語法不正確（{detail}）", "檢查該行與前一行的括號、引號、冒號與縮排"
        case NameError():
            return f"找不到名稱「{error.name}」（{detail}）", "檢查拼字與大小寫，或先定義、匯入它"
        case ModuleNotFoundError():
            return (
                f"找不到模組「{error.name}」",
                "檢查拼字；沒有安裝時，先安裝到 LabControl 使用的 Python",
            )
        case ZeroDivisionError():
            return "除以零", "檢查該行的除數"
        case FileNotFoundError():
            return f"找不到檔案「{error.filename}」", "檢查路徑；相對路徑由目前的工作資料夾開始"
        case MemoryError():
            return f"記憶體不足（{detail}）", "減少資料的大小，或分段計算"
        case RecursionError():
            return "函式呼叫自己的層數太多", "檢查遞迴結束的條件"
        case TypeError() if "'Variable'" in message:
            return (
                f"工作區的變數不能直接計算（{detail}）",
                "以 .values 取得數值，例如 speed.values * 2",
            )
    return f"執行時發生錯誤（{detail}）", "依追蹤內容檢查該行"


def main() -> None:
    # 通訊使用另外複製的管道；程式或 C 函式庫直接寫到標準輸出時，才不會破壞通訊。
    requests = os.fdopen(os.dup(0), "rb")
    channel = Channel(os.dup(1))
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    os.dup2(2, 1)
    sys.stdin = _NoInput()
    sys.stdout, sys.stderr = _OutputStream(channel, False), _OutputStream(channel, True)
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_leave_channel)
    Worker(requests, channel).serve()


def _leave_channel() -> None:
    """``os.fork`` 產生的程序不可使用通訊的管道，改寫到一般的輸出。"""
    sys.stdout = sys.stderr = os.fdopen(os.dup(2), "w", encoding="utf-8", buffering=1)
