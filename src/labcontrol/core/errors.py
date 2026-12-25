"""使用者看得懂的錯誤：哪個模組、哪個埠、什麼原因、如何修正。"""

from __future__ import annotations


class LabControlError(Exception):
    """所有可預期錯誤的基底。

    ``reason`` 與 ``fix`` 以繁體中文撰寫，介面直接顯示，因此兩者都必填。
    ``port_label`` 是埠在訊息中的名稱，省略時使用 ``port``。
    """

    def __init__(
        self,
        reason: str,
        *,
        fix: str,
        block: str | None = None,
        port: str | None = None,
        port_label: str | None = None,
    ) -> None:
        if not reason.strip() or not fix.strip():
            raise ValueError("錯誤必須同時說明原因與修正方式")
        if port is not None and block is None:
            raise ValueError("指定埠時必須同時指定模組")
        self.reason = reason
        self.fix = fix
        self.block = block
        self.port = port
        self.port_label = port_label
        super().__init__(reason)

    def __str__(self) -> str:
        where = ""
        if self.block is not None:
            where = f"模組「{self.block}」"
            if self.port is not None:
                where += f"的埠「{self.port_label or self.port}」"
            where += "："
        return f"{where}{self.reason}\n修正方式：{self.fix}"


class MissingDependencyError(LabControlError):
    """缺少選用套件；只影響需要它的功能。"""


class SpecError(LabControlError):
    """模組開發者寫錯規格或沒有遵守模組介面。"""


def visible(text: str) -> str:
    """把控制字元與改變文字方向的字元換成跳脫寫法。

    模型檔可能來自別人；原樣輸出時，這些字元可以隱藏或改寫畫面上的內容。
    """
    return "".join(
        c if c.isprintable() or c in "\n\t" else c.encode("unicode_escape").decode("ascii")
        for c in text
    )
