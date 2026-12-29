# 傳動元件

類型代號都以 `labcontrol.mechanical.` 開頭，和[機械元件](mechanical.md)同一類。有齒輪、皮帶與鏈條（轉動對轉動），以及齒條與皮帶滑台、螺桿（轉動對直線）。

## 共同規則

- **理想的比例，沒有自己的狀態**：負載側的速度與位置直接由輸入側決定，沒有齒隙、打滑與彈性。
- **接在一個[慣量](mechanical.md#慣量-inertia)上**：慣量的角速度與角度接到 `w1` 與 `angle1`，`t1` 接回慣量，正負號用「**－**」。兩個方向都接上不會形成代數迴路。
- **負載力 `f2` 或負載力矩 `t2`** 以阻擋正方向的運動為正，可以直接接彈簧與阻尼的輸出（傳動接在它們的 `a` 端）。有好幾個負載時先用「加減」合計；不接時視為 0。
- **負載的重量不會自動計算**：垂直的滑台要把 `m g` 當成負載力接上，正方向朝上時是正值。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)。
- 預設值不是特定產品的規格，也**沒有和實體比對**。

| 埠 | 內容 |
|---|---|
| 輸入 `w1`、`angle1` | 輸入側的角速度（rad/s）與角度（rad），都必須連接 |
| 輸入 `t2` 或 `f2` | 負載力矩（N·m）或負載力（N），可以不接 |
| 輸出 `w2`、`angle2` 或 `v2`、`x2` | 負載側的角速度與角度，或速度（m/s）與位置（m） |
| 輸出 `t1` | 沒有損失時傳回輸入側的力矩（N·m） |
| 輸出 `added` | 折算慣量（kg·m²），標示 `J`；`load` 大於 0 時才有，接到慣量的 `J` |
| 輸出 `friction` | 損失的摩擦力矩（N·m），標示 `Tf`；`efficiency` 小於 1 時才有，接到慣量的 `Tf` |

慣量的 `Tf` 要先開啟參數[「外加的摩擦力矩的輸入」](mechanical.md#外加的摩擦)。`added` 與 `friction` 出現而沒有接上時，檢查模型會提醒「輸出沒有使用」；忽略它會漏掉負載的慣量或損失。

輸入每轉 1 rad，負載側移動 `k`，反向時 `k` 是負值：

`輸出速度 = k × w1`，`t1 = k × 負載`，`added = k² × load`，`friction = |k × 負載| ×（1/η − 1）`

## 效率

填入的 `efficiency`（η）是**輸入側帶動負載**時的效率。等速時輸入側需要的力矩是：

| 情形 | 需要的力矩（`T = k × 負載` 的大小） |
|---|---|
| 帶動負載，例如上升 | `T / η` |
| 負載帶動輸入側，例如下降 | `T ×（2 − 1/η）` |
| 停住 | 兩者之間都不會動 |

- 損失以摩擦表示，方向永遠和運動相反，因此不會產生能量，停住時速度剛好是 0。
- **自鎖**：`2 − 1/η` 是反過來帶動時的效率。η 不超過 0.5 時它不大於 0，輸入側沒有力矩也會停住。
- 兩個方向的損失相同是假設。對螺紋來說，它和摩擦角的公式在導程角與摩擦角都小時相符；有兩個方向的實測效率時，請分別確認。
- **沒有負載時也存在的損失**（軸承、油封與預壓）和負載無關，填在慣量的[摩擦](mechanical.md#摩擦)。
- **加速負載所需的力矩沒有計入損失**：直接填在 `load` 的慣量視為沒有損失地加速，因此有損失時，加速會略快。負載的慣量占大部分又需要準確的加速時間時，`load` 填 0，把負載做成另一個慣量，經[扭轉彈簧](mechanical.md#扭轉彈簧-torsion_spring)與旋轉阻尼（有彈性的軸）接在輸出，這時全部的力矩都經過傳動。
- **兩組有損失的傳動不能直接相接**，前一組不會計算後一組的摩擦與折算慣量。請合成一組：減速比相乘、效率相乘，中間軸的慣量折算到輸入側；或在中間加上慣量與有彈性的軸。

## 齒輪 `gear`

`k = 1 / 減速比`。也可以表示行星減速機。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `ratio` | 減速比 | 5 | 輸入轉速 ÷ 輸出轉速，也就是從動齒數 ÷ 主動齒數；增速時小於 1 |
| `reversed` | 反向 | 否 | 一對外齒輪的轉向相反；經過偶數次嚙合或行星減速機通常相同 |
| `load` | 負載側的慣量 | 0 kg·m² | 和輸出軸一起轉動的物體 |
| `efficiency` | 效率 | 1 | 大於 0，最大是 1；可以輸入 `90 %` |

齒輪本身的慣量：主動輪加到輸入側的慣量，從動輪加到 `load`。齒隙使用[角度擋塊](mechanical.md#角度擋塊-angle_stop)，接在輸出與另一個慣量之間。

## 皮帶與鏈條 `belt`

`k = 主動輪直徑 / 從動輪直徑`，兩軸的轉向相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `driver` | 主動輪直徑 | 0.02 m | 節圓直徑，可以輸入 `20 mm` |
| `driven` | 從動輪直徑 | 0.06 m | 節圓直徑 |
| `reversed` | 反向 | 否 | 交叉的皮帶 |
| `load` | 負載側的慣量 | 0 kg·m² | 和從動輪一起轉動的物體 |
| `efficiency` | 效率 | 1 | 大於 0，最大是 1 |

只使用兩個直徑的比例，因此同步皮帶與鏈條可以都填齒數，不加單位。沒有打滑與皮帶的伸長；皮帶的質量可以用 `質量 × (主動輪直徑 / 2)²` 加到輸入側的慣量。

## 齒條與皮帶滑台 `rack`

`k = 輪子直徑 / 2`。可以表示齒輪與齒條、皮帶帶動的滑台、捲筒吊起重物，以及不打滑的車輪。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `diameter` | 輪子直徑 | 0.02 m | 節圓直徑；同步皮帶輪是 `齒數 × 齒距 / π` |
| `reversed` | 反向 | 否 | 輸入正轉時往負方向移動 |
| `load` | 負載側的質量 | 0 kg | 一起移動的物體，包含皮帶 |
| `efficiency` | 效率 | 1 | 大於 0，最大是 1 |

捲筒的繩索只能拉不能推，這裡沒有判斷鬆弛。

## 螺桿 `screw`

`k = 導程 / 2π`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `lead` | 導程 | 0.005 m | 每轉一圈移動的距離；多線螺紋是螺距乘以線數 |
| `reversed` | 反向 | 否 | 左旋，或正方向相反 |
| `load` | 負載側的質量 | 0 kg | 螺帽、滑台與工作物 |
| `efficiency` | 效率 | 1 | 滾珠螺桿較高；滑動的梯形螺桿較低，常會自鎖。依資料手冊或量測填入 |

螺桿本身的慣量加到輸入側的慣量。

## 使用時注意

- 執行中可以調整所有參數，但 `load` 不能在 0 與大於 0 之間切換，`efficiency` 不能在 1 與小於 1 之間切換，因為輸出的埠會改變。改變比例時負載側的位置會跳變，這不是真實的物理過程。
- 負載側的位置由輸入側的角度算出，開始的位置以慣量的初始角度決定。
- **線性化**：損失隨負載的大小改變，正在移動時得到的阻尼已經包含效率；停住時輸入不影響任何狀態。設計控制器時可以先把效率設為 1，並移除 `friction` 的連線。
- 求解器的建議和[摩擦](mechanical.md#摩擦)相同：變步長會停在停住與起滑的時刻，定步長最多晚一步。

## 例子

以導程 5 mm 的螺桿提升 10 kg 的滑台，效率 0.4。提升需要 `m g × 導程 / 2π / 0.4` 約 0.195 N·m。馬達先以 0.25 N·m 提升 1 秒再斷電：螺桿自鎖，滑台再上升約 12 mm 後停住，不會落下。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
torque = model.add(
    "labcontrol.sources.step",
    "馬達力矩",
    {"initial_value": Quantity(0.25, "N*m"), "final_value": 0, "step_time": 1},
)
weight = model.add("labcontrol.sources.constant", "重量", {"value": Quantity(98.0665, "N")})
motor = model.add(
    "labcontrol.mechanical.inertia",
    "馬達與螺桿",
    {"inertia": Quantity(5, "kg*cm**2"), "signs": "+-", "outside": True},
)
screw = model.add(
    "labcontrol.mechanical.screw",
    "螺桿",
    {"lead": Quantity(5, "mm"), "load": 10, "efficiency": 0.4},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
model.connect((torque, "y"), (motor, "t1"))
model.connect((motor, "w"), (screw, "w1"))
model.connect((motor, "angle"), (screw, "angle1"))
model.connect((weight, "y"), (screw, "f2"))
model.connect((screw, "t1"), (motor, "t2"))
model.connect((screw, "added"), (motor, "added"))
model.connect((screw, "friction"), (motor, "friction"))
model.connect((screw, "v2"), (scope, "u1"))
model.connect((screw, "x2"), (scope, "u2"))

with Simulation(compile_model(model), step="0.01", solver="rk45") as simulation:
    simulation.run("3")
record = simulation.result["紀錄"]
speed, height = (series.values for series in record.series)
for moment in (1, 2, 3):
    k = list(record.time).index(moment)
    print(f"{moment} s：{1000 * speed[k]:.2f} mm/s，{1000 * height[k]:.2f} mm")
```

輸出：

```text
1 s：86.29 mm/s，43.14 mm
2 s：0.00 mm/s，55.29 mm
3 s：0.00 mm/s，55.29 mm
```
