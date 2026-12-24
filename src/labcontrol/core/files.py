"""檔案寫入的共用工具。"""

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
