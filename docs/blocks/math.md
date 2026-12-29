# 數學模組

類型代號都以 `labcontrol.math.` 開頭。輸出埠都是 `y`；單一輸入的埠是 `u`，多個輸入依序是 `u1`、`u2`…。

## 共同規則

- **維度**：逐元素計算，可接純量、向量與矩陣。純量可與任何維度一起計算；兩個不是純量的輸入維度必須相同。
- **取樣時間**：跟隨輸入。輸入都是離散訊號時，只在取樣時刻計算。
- **單位**：都以 SI 數值計算。加減、最大最小、四象限反正切、平方和的平方根與餘數的輸入單位須相同，例如公尺與秒相加會列為警告；乘除、增益、平方與平方根的輸出由輸入推導。指數、對數、雙曲與反三角函數的輸入須沒有單位。增益只填數字時不知道它的單位，輸出也不知道；確實沒有單位時，單位填 `1`。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。
- **除以零與超出定義域**：輸出正負無限大或 NaN（不是數值），模擬繼續執行。這個值進入積分等狀態時，模擬會停止，並指出訊號最先在哪個模組變成無限大或 NaN。NaN 進入任何運算，結果通常仍是 NaN。
- **求解器**：絕對值、最大最小與有跳變的函數，在變步長求解時會停在轉折或跳變的時刻。定步長求解器不會另外停下，附近的誤差約與步長成正比。

## 加減 `sum`

例如正負號為 `+-+` 時，`y = u1 − u2 + u3`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `signs` | 正負號 | `++` | 每個輸入一個 `+` 或 `-`，共 1 到 32 個 |

執行中可以改正負號，不能改輸入個數。

## 乘除 `product`

由左到右逐元素計算。例如運算符號為 `**/` 時，`y = u1 × u2 ÷ u3`；為 `/` 時，`y = 1 ÷ u1`。不是矩陣乘法。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `operations` | 運算符號 | `**` | 每個輸入一個 `*` 或 `/`，共 1 到 32 個 |

| 情形 | 輸出 |
|---|---|
| 非零的數 ÷ 0 | 正負無限大 |
| 0 ÷ 0 | NaN |

執行中可以改運算符號，不能改輸入個數。

## 增益 `gain`

`y = gain × u`，逐元素相乘。增益是向量或矩陣時，輸入須是純量或相同維度。不是矩陣乘法。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `gain` | 增益 | 1 | 純量、向量或矩陣 |

執行中可以改數值，不能改維度。

## 絕對值 `abs`

`y = |u|`，沒有參數。

## 最大最小 `minmax`

逐元素比較所有輸入，輸出最大值或最小值。任何一個輸入是 NaN 時，輸出是 NaN。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `function` | 運算 | `max` | `max` 是最大值，`min` 是最小值 |
| `inputs` | 輸入個數 | 2 | 2 到 32 |

執行中可以切換最大與最小，不能改輸入個數。

## 數學函數 `function`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `function` | 函數 | `sqrt` | 見下表，執行中不能更換 |

### 可用的函數

三角函數的輸入與反三角函數的輸出，單位都是 rad。時鐘的單位是秒，不能直接接到三角函數，請先經過增益，增益的數值就是角頻率。

| 代號 | 公式 | 超出定義域或特殊情形 |
|---|---|---|
| `sqrt` | √u | u < 0：NaN |
| `signed_sqrt` | u 的正負號 × √\|u\| | 適合流向可能反轉的流量計算 |
| `square` | u² | |
| `pow` | u1 的 u2 次方 | u1 < 0 且 u2 不是整數：NaN；u1 = 0 且 u2 < 0：無限大；0 的 0 次方：1 |
| `exp` | e 的 u 次方 | u 大於約 709.78：無限大 |
| `log` | ln u | u = 0：負無限大；u < 0：NaN |
| `log10` | log₁₀ u | 同上 |
| `sin` | sin u | |
| `cos` | cos u | |
| `tan` | tan u | 在 90° 的奇數倍附近數值極大 |
| `asin` | arcsin u | \|u\| > 1：NaN |
| `acos` | arccos u | \|u\| > 1：NaN |
| `atan` | arctan u，介於 ±π/2 | |
| `atan2` | 點（x = u2，y = u1）的方向角，介於 ±π | 原點：0 |
| `sinh` | sinh u | \|u\| 大於約 710：正負無限大 |
| `cosh` | cosh u | \|u\| 大於約 710：無限大 |
| `tanh` | tanh u | |
| `hypot` | √(u1² + u2²) | 中間計算不會溢位 |
| `mod` | u1 除以 u2 的餘數，正負號與 u2 相同 | u2 = 0：NaN |
| `sign` | u > 0 為 1，u < 0 為 −1，u = 0 為 0 | |
| `round` | 四捨五入到整數，剛好一半時遠離 0，例如 −2.5 得到 −3 | |
| `floor` | 不大於 u 的最大整數 | |
| `ceil` | 不小於 u 的最小整數 | |

## 例子

比例控制器的計算：誤差 = 目標 − 量測，命令 = 3 × 誤差。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
target = model.add("labcontrol.sources.step", "目標", {"step_time": 0.2, "final_value": 5})
measured = model.add("labcontrol.sources.constant", "量測", {"value": 1})
error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
command = model.add("labcontrol.math.gain", "命令", {"gain": 3})
model.connect((target, "y"), (error, "u1"))
model.connect((measured, "y"), (error, "u2"))
model.connect((error, "y"), (command, "u"))

with Simulation(compile_model(model), step="0.1") as simulation:
    simulation.run("0.3", lambda s: print(f"{s.time:.1f} s：命令 {s.signals[3]:g}"))
```

輸出：

```text
0.0 s：命令 -3
0.1 s：命令 -3
0.2 s：命令 12
0.3 s：命令 12
```
