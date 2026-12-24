# 自訂模組

類型代號都以 `labcontrol.custom.` 開頭。

## Python 函數 `python_function`

用自己寫的 Python 函數計算輸出，適合模組庫沒有的非線性公式。

> **安全提醒**：程式碼沒有隔離保護，擁有與 LabControl 相同的權限，可以讀寫檔案或連線網路。只執行自己寫的，或看過全文並確認來源可信的程式碼。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `code` | 程式碼 | 輸出 = `p[0]` × `u[0]` | 須定義函數 `outputs(t, u, p)` |
| `inputs` | 輸入個數 | 1 | 0 到 32 個，埠為 `u1`、`u2`…；0 個時可當作訊號源 |
| `sizes` | 各輸出的長度 | `[1]` | 每個輸出填一個值，共 1 到 32 個，埠為 `y1`、`y2`…。1 是純量，2 以上是向量，0 是與輸入的維度相同 |
| `values` | 參數值 | `[1]` | 程式碼中的 `p`；可在執行中調整，但個數不能改變 |

### 函數的寫法

```text
def outputs(t, u, p):
    return p[0] * np.sin(u[0]), u[1] ** 2
```

- `t` 是時間（秒）。`u` 依序是各輸入，第一個輸入 `u1` 是 `u[0]`。`p` 是參數值，第一個是 `p[0]`。
- 只有一個輸出時直接回傳它的值；有多個輸出時依序回傳相同個數的值。
- 可直接使用 `np`（NumPy）與 `math`，其他套件用 `import` 載入。
- 輸入與輸出都是數值。布林訊號先用[切換開關](logic.md)換成數值；回傳布林時用 `float(...)` 轉換。
- 不檢查單位，數值一律是 SI。

### 使用限制

- **不可記住前一次的值。** 求解器在一步之內會多次呼叫函數，次數與順序不固定，用全域變數累加會得到錯誤的結果。需要記憶時，把輸出接到積分或單位延遲，再接回輸入。
- 每次開始模擬都重新執行整份程式碼，因此全域變數會回到初始值。檔案讀取等費時的準備工作可放在函數外面，每次模擬只做一次。
- 輸入是唯讀的，不可就地修改；需要時先用 `.copy()` 複製。
- 所有輸入都會立即影響輸出。把輸出直接接回輸入會形成代數迴路，中間須有積分或延遲。
- 變步長求解不知道函數在哪裡跳變，只靠誤差控制縮小步長。需要準確停在切換時刻時，改用比較、切換開關等內建模組。
- 函數陷入無窮迴圈時無法中斷，只能關閉程式。

### 同意執行

含有自訂程式碼的模型，在同意之前不能模擬；建立、檢查、開啟與存檔都不會執行程式碼。這項規則也適用於自己剛寫的程式碼。

```text
for block_id, code in model.pending_code.items():
    print(model.node(block_id).name, code, sep="\n")   # 先看過全文
model.approve_code(model.pending_code)                  # 確認可信後才同意
```

- 同意的對象是程式碼的內容。修改程式碼後須重新同意；改名或調整其他參數不用。
- 同意只在這次開啟的模型中有效，不會存進檔案，因此每次開啟檔案都要重新同意。
- 在命令列執行時，以[指紋](../USER_GUIDE.md#執行含有自訂程式碼的檔案)同意。

### 錯誤訊息

語法錯誤在填入程式碼時就會發現，不能加入模型。執行中發生例外時模擬停止，訊息會指出模組、行號與該行內容；錯誤發生在 NumPy 等套件裡時，指出的是呼叫它的那一行。停止前的紀錄仍可取得。

`1 / u[0]` 這類訊號除以零得到無限大，不算例外；`1 / t` 在時刻 0 則會發生 `ZeroDivisionError`，因為 `t` 是一般的 Python 數值。

## 例子

水槽底部的流出量與水位的平方根成正比：dh/dt = −k·√h。水位開始時 1 m，k = 0.2 m^0.5/s，水位的解析解是 (1 − 0.1·t)²。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

code = """
def outputs(t, u, p):
    level = max(u[0], 0.0)
    return -p[0] * math.sqrt(level)
"""

model = Model(load_library())
outflow = model.add("labcontrol.custom.python_function", "流出", {"code": code, "values": [0.2]})
tank = model.add("labcontrol.continuous.integrator", "水位", {"initial_value": 1})
scope = model.add("labcontrol.output.scope", "示波器")
model.connect((outflow, "y1"), (tank, "u"))
model.connect((tank, "y"), (outflow, "u1"))
model.connect((tank, "y"), (scope, "u1"))
model.approve_code(model.pending_code)  # 程式碼是自己寫的，同意執行

with Simulation(compile_model(model), step=0.01) as simulation:
    simulation.run(8)
record = simulation.result["示波器"]
for i in range(0, 801, 200):
    t, level = record.time[i], record.values[i]
    print(f"{t:.0f} s：{level:.4f} m（解析解 {(1 - 0.1 * t) ** 2:.4f} m）")
```

輸出：

```text
0 s：1.0000 m（解析解 1.0000 m）
2 s：0.6400 m（解析解 0.6400 m）
4 s：0.3600 m（解析解 0.3600 m）
6 s：0.1600 m（解析解 0.1600 m）
8 s：0.0400 m（解析解 0.0400 m）
```
