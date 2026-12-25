"""檔案寫入與保留原檔的共用工具。"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO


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
