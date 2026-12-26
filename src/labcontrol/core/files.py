"""檔案寫入與保留原檔的共用工具。"""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt


@contextlib.contextmanager
def replacing(path: str | os.PathLike[str]) -> Iterator[BinaryIO]:
    """寫入暫存檔，全部成功後才取代 ``path``；中途失敗時原有的檔案不變，也不留下暫存檔。"""
    target = Path(path).resolve()  # 路徑是符號連結時，更新它指向的檔案
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    # 建立失敗時不可進入下方的清理，否則會刪除別人的檔案。
    with open(temporary, "xb") as file:
        try:
            yield file
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise
    try:
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def replace_file(path: str | os.PathLike[str], data: bytes) -> None:
    """以 ``data`` 作為整個檔案的內容；失敗時原有的檔案不變。"""
    with replacing(path) as file:
        file.write(data)


def keep_copy(path: str | os.PathLike[str], tag: str) -> Path:
    """在旁邊保留一份 ``path`` 的副本，例如 ``a.lcmodel`` → ``a.v1.lcmodel``；不取代既有的檔案。"""
    source = Path(path)
    data = source.read_bytes()
    number = 1
    while True:
        extra = "" if number == 1 else f"-{number}"
        target = source.with_name(f"{source.stem}.{tag}{extra}{source.suffix}")
        try:
            file = open(target, "xb")
        except FileExistsError:
            number += 1
            continue
        with file:
            try:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                file.close()
                with contextlib.suppress(OSError):
                    target.unlink()
                raise
        return target


def fingerprint(path: str | os.PathLike[str]) -> str | None:
    """檔案內容的指紋，用來發現檔案被改過；檔案不存在時是 None，無法讀取時是空字串。"""
    try:
        return fingerprint_of(Path(path).read_bytes())
    except FileNotFoundError:
        return None
    except OSError:
        return ""


def fingerprint_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FileLock:
    """以鎖定檔表示「還在使用」。程式不論如何結束，作業系統都會解除鎖定，不必猜測程序是否還在。

    已被鎖定或無法建立時丟出 ``OSError``。
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = Path(path)
        self._file: int | None = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                msvcrt.locking(self._file, msvcrt.LK_NBLCK, 1)
        except BaseException:
            os.close(self._file)
            raise

    def release(self, *, remove: bool) -> None:
        """解除鎖定；``remove`` 表示一併刪除鎖定檔。可重複呼叫。"""
        if self._file is None:
            return
        os.close(self._file)  # Windows 不能刪除開啟中的檔案，因此先關閉
        self._file = None
        if remove:
            with contextlib.suppress(OSError):
                self._path.unlink()
