"""不讓介面停住的背景工作。"""

from __future__ import annotations

import threading
from collections.abc import Callable


class Lookup[T]:
    """在背景執行的工作，例如讀取控制板的通道或匯入檔案。結果由介面的定時器查看。

    不能中途取消；不再需要時直接丟棄。``after`` 是前一個工作，等它結束後才開始，避免兩個工作
    同時開啟同一個連接埠。
    """

    def __init__(self, action: Callable[[], T], after: Lookup | None = None) -> None:
        self.result: T | None = None
        self.error: Exception | None = None
        self._done = threading.Event()

        def work() -> None:
            if after is not None:
                after.wait()
            try:
                self.result = action()
            except Exception as error:  # 程式的缺陷也要交給使用者
                self.error = error
            finally:
                self._done.set()

        threading.Thread(target=work, name="LabControl 背景工作", daemon=True).start()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)
