"""交給分析工具的模型副本。不依賴 Qt。"""

from __future__ import annotations

from pathlib import Path

from labcontrol.apps.workbench import Script, SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model

_UNSAVED = "模型.lcmodel"  # 還沒有存檔時，程式中的檔名


class ModelCopy:
    """開啟的模型在某個時刻的副本，之後編輯模型不影響它。

    自訂程式碼須由使用者先同意，``model`` 的同意狀態會帶過來。``modified`` 表示和 ``path`` 的檔案
    不同；``adjusted`` 是操作面板調整過、沒有寫入模型的參數個數。
    """

    def __init__(
        self,
        model: Model,
        settings: SimulationSettings,
        title: str,
        path: Path | None = None,
        modified: bool = False,
        adjusted: int = 0,
    ) -> None:
        if model.pending_code:
            raise SettingsError(
                "模型的自訂程式碼還沒有同意執行", fix="檢視程式碼並同意後，再分析模型"
            )
        self.model = model.copy()
        code = self.model.pending_code
        self.has_code = bool(code)
        self.model.approve_code(code)
        self.settings, self.title, self.path = settings, title, path
        self.modified, self.adjusted = modified, adjusted

    @property
    def notes(self) -> tuple[str, ...]:
        if not self.adjusted:
            return ()
        return (
            f"使用方塊圖中的參數，不包含操作面板調整過的 {self.adjusted} 個；"
            "要使用調整後的數值時，先在方塊圖修改",
        )

    def write_loading(self, script: Script) -> tuple[str, str]:
        """在程式中載入存檔的模型，傳回模型與模擬設定在程式中的寫法。"""
        if self.path is None:
            script.add("# 模型還沒有存檔：先在主視窗儲存，並把下面的檔名改成它的位置")
        elif self.modified:
            script.add("# 模型有還沒有儲存的修改：先在主視窗儲存，才會得到相同的結果")
        opened, model = script.temporary("opened"), script.temporary("model")
        path = str(self.path or _UNSAVED)
        library = script.call(load_library)
        script.add(f"{opened} = {script.call(load_model, repr(path), library)}")
        script.add(f"{model} = {opened}.model")
        if self.has_code:
            script.add(f"{model}.approve_code({model}.pending_code)  # 同意執行模型中的自訂程式碼")
        return model, f"{opened}.settings"
