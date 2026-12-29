# 訊號源模組

類型代號都以 `labcontrol.sources.` 開頭。輸出埠都是 `y`；參數都可以在執行中調整。

## 共同規則

- **跳變時刻的值**：取跳變後的值。例如步階時刻是 1 秒，則 `t < 1` 為初始值，`t = 1` 起為最終值。
- **單位**：除時鐘輸出秒以外，輸出的單位由參數推導，例如最終值填 `5 V` 時輸出是 V；只填數字時不知道單位。初始值與最終值、振幅與偏移的單位須相同。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。參數可以附單位輸入，例如 `Quantity(100, "rpm")`，會換算為 SI（10.47 rad/s）。溫度可以用 °C 輸入，溫差用 `delta_degC`；振幅一定是溫差。見[輸入溫度](../USER_GUIDE.md#單位的檢查)。
- **取樣時間**：常數是常值，其他都是連續。
- **求解器**：變步長求解器會剛好停在跳變時刻，跳變本身不增加誤差。定步長求解器不會另外停下：跳變時刻剛好在步長的整數倍時沒有額外誤差，否則附近的誤差約與步長成正比。因此週期、占空比與起始時刻最好能讓跳變落在步長的整數倍上。
- **定步長的步長須明顯小於週期**，否則會漏掉脈衝，或讓正弦波看起來像較慢的訊號。

## 常數 `constant`

`y = value`，可以是純量、向量或矩陣。執行中可改數值，不可改維度。

| 參數 | 名稱 | 預設 | 單位 |
|---|---|---|---|
| `value` | 數值 | 1 | — |

## 步階 `step`

`y = initial_value`（`t < step_time`）；`y = final_value`（`t ≥ step_time`）

| 參數 | 名稱 | 預設 | 單位 |
|---|---|---|---|
| `step_time` | 步階時刻 | 1 | s |
| `initial_value` | 初始值 | 0 | — |
| `final_value` | 最終值 | 1 | — |

步階時刻設為 0 或負值時，一開始就是最終值。

## 斜坡 `ramp`

`y = initial_value + slope × max(0, t − start_time)`

| 參數 | 名稱 | 預設 | 單位 |
|---|---|---|---|
| `start_time` | 開始時刻 | 0 | s |
| `slope` | 斜率（每秒） | 1 | — |
| `initial_value` | 初始值 | 0 | — |

## 正弦 `sine`

`y = bias + amplitude × sin(2π × frequency × t + phase)`

| 參數 | 名稱 | 預設 | 單位 | 範圍 |
|---|---|---|---|---|
| `amplitude` | 振幅 | 1 | — | |
| `frequency` | 頻率 | 1 | Hz | 0 到 10⁹ |
| `phase` | 相位 | 0 | rad | |
| `bias` | 偏移 | 0 | — | |

頻率不接受 rad/s，因為與 Hz 相差 2π；請先除以 2π。相位可用 `Quantity(90, "deg")` 輸入。

## 方波 `square`

前半週期為 `bias + amplitude`，後半週期為 `bias − amplitude`。

| 參數 | 名稱 | 預設 | 單位 | 範圍 |
|---|---|---|---|---|
| `amplitude` | 振幅 | 1 | — | |
| `period` | 週期 | 1 | s | 10⁻⁹ 以上 |
| `start_time` | 起始時刻 | 0 | s | |
| `bias` | 偏移 | 0 | — | |

起始時刻只用來平移波形，在它之前方波同樣存在。

## 脈衝 `pulse`

由 `start_time` 開始，每個週期先輸出 `high`，經過 `duty × period` 後回到 `low`。起始時刻之前與次數用完之後都是 `low`。

| 參數 | 名稱 | 預設 | 單位 | 範圍 |
|---|---|---|---|---|
| `low` | 低位 | 0 | — | |
| `high` | 高位 | 1 | — | |
| `period` | 週期 | 1 | s | 10⁻⁹ 以上 |
| `duty` | 占空比 | 0.5 | 1 | 0 到 1 |
| `start_time` | 起始時刻 | 0 | s | |
| `count` | 次數 | 0（不限） | — | 0 以上的整數 |

單一脈衝把次數設為 1。占空比為 0 時一直是低位，為 1 時每個週期都是高位。

執行中改變週期時，波形由起始時刻重新推算，因此相位可能突然改變。

## 時鐘 `clock`

`y = t`，單位為秒，沒有參數。

## 例子

建立單一脈衝，並在每個時刻印出輸出：

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
model.add("labcontrol.sources.pulse", "閥門命令", {"start_time": 0.2, "period": 0.4, "count": 1})

with Simulation(compile_model(model), step="0.1") as simulation:
    simulation.run("0.6", lambda s: print(f"{s.time:.1f} s：{s.signals[0]:g}"))
```

輸出：

```text
0.0 s：0
0.1 s：0
0.2 s：1
0.3 s：1
0.4 s：0
0.5 s：0
0.6 s：0
```

其他訊號源只需更換類型代號與參數。
