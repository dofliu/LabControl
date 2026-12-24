# 使用說明

適用版本：0.0.1。本檔只說明已經可以使用的功能。

## 安裝

步驟見 [README](../README.md#安裝)。安裝後執行 `labcontrol info`，必要套件都應顯示版本編號。

## 開啟程式

執行 `labcontrol` 或 `python -m labcontrol`，會出現主視窗。目前視窗只有：

- **檔案 → 結束**（Ctrl+Q）：關閉程式。
- **說明 → 關於 LabControl**：顯示版本。

圖形介面還不能建立模型或模擬，操作面板與硬體連線也還沒有完成，進度見 [ROADMAP](../ROADMAP.md)。

## 用 Python 建立並執行模型

目前內建九類模組，公式、參數與可直接執行的例子見各自的說明：

- [訊號源](blocks/sources.md)：常數、步階、斜坡、正弦、方波、脈衝、時鐘。
- [數學](blocks/math.md)：加減、乘除、增益、絕對值、最大最小、數學函數。
- [邏輯與路由](blocks/logic.md)：比較、邏輯、切換開關、合併、分解。
- [連續動態](blocks/continuous.md)：積分、轉移函數、狀態空間。
- [離散動態](blocks/discrete.md)：單位延遲、零階保持、離散轉移函數。
- [非線性](blocks/nonlinear.md)：飽和、死區、遲滯。
- [輸出](blocks/output.md)：示波器資料、終端、記錄到工作區。
- [控制器](blocks/control.md)：PID。
- [自訂](blocks/custom.md)：Python 函數。

可以組成並模擬連續系統，例如[質量－彈簧－阻尼](blocks/continuous.md#例子)，也可以用離散控制器控制連續的受控體，例如[取樣控制](blocks/discrete.md#例子)，以遲滯模組做[溫度開關](blocks/nonlinear.md#例子)，或以 [PID](blocks/control.md) 控制受控體，包含輸出限制與手動自動切換。要取得模擬資料時，把訊號接到示波器資料或記錄到工作區模組，模擬後由 `simulation.result` 讀取時間、名稱、單位與數值，寫法見[取得結果](blocks/output.md#取得結果)。也可以用 `on_step` 在每一步執行自己的函式。

記錄筆數有上限（預設 100 萬筆，可調整）。達到上限時會出現 `RecordingLimitWarning` 警告，並說明少的是最早還是後來的資料。

除以零或超出定義域（例如負數開根號）時，輸出是無限大或 NaN。這個值進入積分等狀態時模擬會停止，錯誤訊息會指出它最先在哪個模組出現。

## 存檔與載入

模型與模擬設定可以一起存成副檔名 `.lcmodel` 的文字檔：

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

library = load_library()
model = Model(library)
source = model.add("labcontrol.sources.step", "輸入", {"step_time": Quantity(500, "ms")})
plant = model.add("labcontrol.continuous.transfer_function", "受控體")
scope = model.add("labcontrol.output.scope", "示波器")
model.connect((source, "y"), (plant, "u"))
model.connect((plant, "y"), (scope, "u1"))
save_model("first_order.lcmodel", model, SimulationSettings(solver="rk4", step="0.01", stop_time="2"))

opened = load_model("first_order.lcmodel", library)
for problem in opened.model.check().problems:
    print(problem)
s = opened.settings
with Simulation(compile_model(opened.model), s.step, s.solver, rtol=s.rtol, atol=s.atol) as simulation:
    simulation.run(s.stop_time)
record = simulation.result["示波器"]
print(f"{record.time[-1]:g} s：{record.series[0].values[-1]:.4f}")
```

輸出：

```text
2 s：0.7769
```

- 檔案保留輸入時的單位。相同的模型存出相同的文字，適合用 git 管理。
- 缺少外掛或參數有問題時仍可開啟，`check()` 會列出原因。這些模組的資料會保留，再次存檔不會遺失；處理好之前不能模擬。
- 舊版檔案會自動升級，磁碟上的檔案不變，直到再次存檔。較新版本的檔案無法開啟，須更新 LabControl。
- 開啟檔案不會執行檔案中的任何內容。

### 含有自訂程式碼的檔案

檔案含有 [Python 函數](blocks/custom.md)模組時，`check()` 會列出「尚未同意執行」，同意之前不能模擬。先看過 `model.pending_code` 列出的全文，確認來源可信後，再執行 `model.approve_code(model.pending_code)`。每次開啟檔案都要重新同意。

> 自訂程式碼沒有隔離保護，擁有與 LabControl 相同的權限。不清楚用途的程式碼不要同意。

## 外掛模組

外掛是另外安裝的 Python 套件，可以增加模組種類。用 `pip install` 裝在同一個虛擬環境即可，不需要設定。目前可以載入並檢查外掛，但在命令列執行與編輯器完成前，還不能從介面執行其中的模組。

執行 `labcontrol info` 查看狀態：`[模組]` 列出各來源的模組數，`[停用]` 說明無法使用的外掛、原因與修正方式。某個外掛有問題時，其他外掛與程式仍可使用。

> 外掛安裝後擁有與 LabControl 相同的權限，沒有隔離保護。只安裝來源可信的外掛。

### 製作外掛

建立一個資料夾，放入兩個檔案。`my_blocks.py`：

```python
from labcontrol.core.block import Block
from labcontrol.core.spec import BlockSpec, ParamSpec, PortSpec


class Offset(Block):
    spec = BlockSpec(
        type_id="my_blocks.offset",
        label="偏移",
        category="數學",
        description="輸出 = 輸入 + 偏移量",
        inputs=(PortSpec("u", "輸入"),),
        outputs=(PortSpec("y", "輸出"),),
        params=(ParamSpec("offset", "偏移量", 0.0, tunable=True),),
    )

    def outputs(self, t, u, xc, xd):
        return (u[0] + self.params["offset"],)


BLOCKS = [Offset]
```

`pyproject.toml`：

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "my-blocks"
version = "0.1.0"

[project.entry-points."labcontrol.blocks"]
main = "my_blocks:BLOCKS"

[tool.setuptools]
py-modules = ["my_blocks"]
```

在該資料夾執行 `pip install -e .`，再執行 `labcontrol info`，應出現 `外掛「my-blocks：main」：1 個`。

類型代號（`type_id`）會寫入模型檔，發布後不要更改，也不可使用 `labcontrol.` 開頭。之後修改參數的名稱、意義或預設值時，提高 `BlockSpec` 的 `version` 並實作 `upgrade_params`，既有的模型檔才能繼續使用；埠不可改名。單位一律使用 SI。模組介面的完整規則見[架構文件](ARCHITECTURE.md#2-模組介面已實作)。

## 常見問題

| 情形 | 處理方式 |
|---|---|
| 顯示「沒有安裝圖形介面套件」 | 在專案目錄執行 `pip install -e ".[gui]"` |
| Linux 顯示「圖形介面套件無法載入」，原因是找不到 `libEGL.so.1` | Ubuntu 執行 `sudo apt install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1` |
| `labcontrol info` 顯示 `[停用]` | 依該行下方的「修正方式」處理；不需要該外掛時以 `pip uninstall` 移除 |
| 將輸出存成檔案後，中文變成 `\u5167` 這類代碼 | 系統編碼不支援中文；先設定環境變數 `PYTHONUTF8=1` 再執行 |

## 硬體安全

目前沒有任何硬體輸出功能。日後加入時，軟體的緊急停止按鈕**不能取代實體急停開關**；會動作或通電的設備都必須另外裝設可直接切斷動力的實體急停。
