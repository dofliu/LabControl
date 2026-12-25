# 子系統

把一組模組收成一個，可以重複使用，也可以多層（最多 20 層）。類型代號都以 `labcontrol.subsystem.` 開頭。

可以在方塊圖中建立、進入與修改，操作方式見[使用說明](../USER_GUIDE.md#子系統)；也可以用 Python 建立，見下方的例子。要在其他模型重複使用時，可以存入[使用者模組庫](../USER_GUIDE.md#使用者模組庫)。

## 子系統 `system`

內容是另一個模型。外側的埠由內層的「子系統輸入」與「子系統輸出」決定，順序由各自的「順序」參數決定。沒有參數。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|

- 外側埠的顯示名稱是內層模組的名稱；連線使用內層模組的識別碼，因此在內層改名後連線仍然有效。
- 模擬前會先展開，只執行內層的模組，因此結果和沒有收成子系統時相同。經過子系統的代數迴路同樣會被找出，並列出完整的路徑；以內層的積分或延遲斷開的回授不會被誤判。
- 內層的模組以路徑識別，例如 `b2/b3`；名稱顯示為「控制器 › 增益」。訊號表、操作面板、紀錄與錯誤訊息都使用這種寫法。
- `Model.inner` 取得的是複本，修改後以 `Model.set_inner` 放回才生效。由同一個內層建立的兩個子系統各自獨立，修改其中一個不影響另一個。
- 刪除內層的輸入或輸出模組後，外側原有的連線會保留並由檢查回報。
- 內層含有自訂程式碼時，同樣要先看過全文並同意才能執行。

## 子系統輸入 `input`

把外側的輸入訊號帶進內層，只能放在子系統內。外側必須接上訊號。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `kind` | 訊號型別 | 數值 | 數值或布林；目前不能傳遞列舉 |
| `order` | 順序 | 1 | 在外側由上往下的順序，由 1 開始；相同時依加入的先後 |

維度與單位不必設定，檢查時直接比對內外兩端的模組。

## 子系統輸出 `output`

把內層的訊號送到外側，只能放在子系統內。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `kind` | 訊號型別 | 數值 | 數值或布林；目前不能傳遞列舉 |
| `order` | 順序 | 1 | 在外側由上往下的順序，由 1 開始；相同時依加入的先後 |

## 例子

一階系統 y' = 2·(u − y) 收成子系統，串接兩個。輸入是 3 時，解析解是 3·(1 − (1 + 2t)·e^(−2t))。

```python
import math

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

library = load_library()
inner = Model(library)
u = inner.add("labcontrol.subsystem.input", "目標")
error = inner.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
gain = inner.add("labcontrol.math.gain", "增益", {"gain": 2})
state = inner.add("labcontrol.continuous.integrator", "積分")
y = inner.add("labcontrol.subsystem.output", "實際")
inner.connect((u, "y"), (error, "u1"))
inner.connect((state, "y"), (error, "u2"))
inner.connect((error, "y"), (gain, "u"))
inner.connect((gain, "y"), (state, "u"))
inner.connect((state, "y"), (y, "u"))

model = Model(library)
source = model.add("labcontrol.sources.constant", "設定", {"value": 3})
first = model.add_subsystem(inner, "第一級")
second = model.add_subsystem(inner, "第二級")
scope = model.add("labcontrol.output.scope", "示波器")
model.connect((source, "y"), (first, u))  # 外側的埠名稱是內層模組的識別碼
model.connect((first, y), (second, u))
model.connect((second, y), (scope, "u1"))

with Simulation(compile_model(model), step=0.01) as simulation:
    simulation.run(3)
record = simulation.result["示波器"]
print("、".join(name for _, name, _ in model.walk() if name.startswith("第一級")))
for i in range(0, 301, 100):
    t = record.time[i]
    exact = 3 * (1 - (1 + 2 * t) * math.exp(-2 * t))
    print(f"{t:.0f} s：{record.values[i]:.4f}（解析解 {exact:.4f}）")
```

輸出：

```text
第一級、第一級 › 目標、第一級 › 誤差、第一級 › 增益、第一級 › 積分、第一級 › 實際
0 s：0.0000（解析解 0.0000）
1 s：1.7820（解析解 1.7820）
2 s：2.7253（解析解 2.7253）
3 s：2.9479（解析解 2.9479）
```
