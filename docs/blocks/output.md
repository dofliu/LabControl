# 輸出模組

類型代號都以 `labcontrol.output.` 開頭。這些模組只有輸入，沒有輸出。

## 共同規則

- **輸入**：可接任何型別、維度與單位，不需要設定。輸入都必須連接。
- **記錄時刻**：輸入是連續訊號時，每個主要時間步記錄一筆；輸入都是離散訊號時，只在取樣時刻記錄。連續與離散訊號接到同一個示波器時，以連續方式記錄。
- **變步長求解**：停在零交越時會多一筆，因此時間間隔不固定。需要固定間隔（例如頻譜分析）時，把抽樣間隔設為 2 以上，或先接零階保持。
- **跳變**：訊號源跳變的時刻記錄跳變後的值；狀態跳變（例如彈跳）的時刻記錄跳變前的值。
- **筆數上限**：達到上限時會發出一次警告，結果的 `problems` 也會說明少了幾筆。緩衝區隨資料成長，不會一開始就佔用上限的記憶體。
- **記憶體**：每筆的時間與每個數值各 8 位元組。示波器接一個純量，記錄 100 萬筆約 16 MB；矩陣或多個輸入依元素個數增加，請視需要降低上限。
- 所有參數都不能在執行中調整。

## 示波器資料 `scope`

把一到多個訊號記錄在同一個時間軸上，供畫圖與分析使用。圖形介面的波形圖尚未完成，目前由程式取得資料。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `inputs` | 輸入個數 | 1 | 1 到 32 個，埠為 `u1`、`u2`… |
| `every` | 抽樣間隔 | 1 | 每幾個取樣時刻記錄一筆；大於 1 時不記錄零交越的時刻 |
| `limit` | 筆數上限 | 1000000 | 1 到 1 億 |
| `keep` | 達上限時 | `latest` | `latest` 保留最新的資料、`first` 保留最早的資料 |

## 記錄到工作區 `to_workspace`

以指定的變數名稱記錄一個訊號，由 `result.variables["變數名稱"]` 取得。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `variable` | 變數名稱 | `data` | 可用中文；不可以數字開頭、含空白，或使用 Python 保留字。同一模型中不可重複 |
| `every` | 抽樣間隔 | 1 | 同示波器資料 |
| `limit` | 筆數上限 | 1000000 | 同示波器資料 |
| `keep` | 達上限時 | `latest` | 同示波器資料 |

## 終端 `terminator`

接收不使用的訊號，不做任何事。用來消除「輸出沒有使用」的警告，表示這個輸出是刻意不接。沒有參數。

## 取得結果

`simulation.result` 是到目前時刻為止的副本，繼續模擬不會改變它。模擬結束或因錯誤停止後仍可取得，因此可以查看發散前的資料；重新開始模擬時清除。

| 寫法 | 內容 |
|---|---|
| `result["示波器"]` | 名稱為「示波器」的模組的紀錄 |
| `result.variables["y"]` | 變數名稱為 `y` 的紀錄 |
| `result.problems` | 紀錄不完整的說明；沒有問題時是空的 |
| `record.time` | 各筆的時刻（秒），由小到大 |
| `record.series` | 各輸入的訊號，依埠的順序 |
| `record.values` | 只有一個訊號時的數值 |
| `record.dropped` | 因筆數上限沒有保留的筆數 |
| `series.name` | 來源模組的名稱；來源有多個輸出時再加上埠的名稱 |
| `series.unit` | SI 單位；`None` 表示來源沒有指定單位 |
| `series.values` | 數值，第一個維度是時間 |
| `series.to("ms")` | 換算成其他單位的數值 |

陣列都是唯讀；需要修改時先用 `.copy()` 複製。

要存成 CSV 時，使用 `labcontrol.apps.export` 的 `write_csv(路徑, record)`，或在[命令列](../USER_GUIDE.md#在命令列檢查與執行)執行模型檔。

## 例子

時間常數 1 s 的系統接上步階輸入。示波器記錄輸入與輸出，另外每 0.5 s 取樣一次存成變數 `y`。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
source = model.add("labcontrol.sources.step", "輸入", {"step_time": 0})
plant = model.add("labcontrol.continuous.transfer_function", "受控體")
sampler = model.add("labcontrol.discrete.zero_order_hold", "取樣", {"period": 0.5})
scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
saved = model.add("labcontrol.output.to_workspace", "存檔", {"variable": "y"})
for start, target in [
    (source, (plant, "u")),
    (plant, (sampler, "u")),
    (source, (scope, "u1")),
    (plant, (scope, "u2")),
    (sampler, (saved, "u")),
]:
    model.connect((start, "y"), target)

with Simulation(compile_model(model), step=0.01) as simulation:
    simulation.run(2)
result = simulation.result

record = result["示波器"]
print(f"示波器：{'、'.join(s.name for s in record.series)}，各 {len(record.time)} 筆")
y = result.variables["y"]
for t, value in zip(y.time, y.values):
    print(f"{t:.1f} s：{value:.4f}")
```

輸出：

```text
示波器：輸入、受控體，各 201 筆
0.0 s：0.0000
0.5 s：0.3935
1.0 s：0.6321
1.5 s：0.7769
2.0 s：0.8647
```
