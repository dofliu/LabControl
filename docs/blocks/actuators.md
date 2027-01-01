# 致動模組

類型代號都以 `labcontrol.actuators.` 開頭。

## 位置伺服 `position_servo`

以脈寬設定角度的伺服機，例如遙控模型用的舵機。輸入 `u` 是脈寬（s），輸出 `y` 是角度（rad），都是純量。需要考慮負載時，可以再加上[負載力矩](#負載力矩)的輸入。

伺服機內部已有位置控制，因此輸入是「要轉到哪裡」，不是電壓。它不能當成一般的馬達做速度或電流控制。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `pulse_low` | 短脈寬 | 1 ms | 必須小於長脈寬 |
| `angle_low` | 短脈寬的角度 | -45° | 脈寬變長而角度變小時，把兩個角度對調 |
| `pulse_high` | 長脈寬 | 2 ms | |
| `angle_high` | 長脈寬的角度 | 45° | 不可和短脈寬的角度相同 |
| `lower` | 角度下限 | -90° | 機構或電路能到達的最小角度 |
| `upper` | 角度上限 | 90° | 機構或電路能到達的最大角度 |
| `max_speed` | 速度上限 | 5 rad/s | 必須大於 0；沒有負載時的轉速 |
| `dead_band` | 死區 | 0 s | 以脈寬表示。停止時，和目前角度的差距超過此值才會轉動 |
| `period` | 更新週期 | 20 ms | 至少 1 µs；50 Hz 的脈波是 20 ms |
| `offset` | 更新偏移 | 0 s | 第一次更新的時刻，必須小於更新週期 |
| `initial_angle` | 初始角度 | 0 | 必須在角度上下限以內 |
| `signs` | 正負號 | 留空 | 每個負載力矩一個符號，例如 `-`；留空時沒有負載力矩的輸入 |
| `stall_torque` | 堵轉力矩 | 0.1 N·m | 必須大於 0；沒有負載力矩的輸入時不使用 |

預設值只是方便開始的數值，不是特定產品的規格。SG90 的資料手冊數值可以由[元件規格庫](../USER_GUIDE.md#元件規格庫)套用。角度可以輸入 `45 deg`，脈寬可以輸入 `500 us`，力矩可以輸入 `1.8 kgf*cm`。

### 計算方式

1. 在偏移、偏移 + 週期、偏移 + 2 × 週期……的時刻讀取脈寬。兩次更新之間的脈寬改變要等到下一次才會讀到，因此延遲在 0 到一個週期之間。
2. 換算角度：`目標 = angle_low + (angle_high - angle_low) × (u - pulse_low) / (pulse_high - pulse_low)`，再限制在角度上下限以內。脈寬超出短、長脈寬時，沿用同一條直線。
3. 停止時，目標和目前角度的差距（換算成脈寬）超過死區才開始轉動；剛好等於死區時不動。轉動中一律改用最新的目標。
4. 以速度上限等速轉到目標，到達後停住。有負載力矩時，速度依下一節計算。

脈寬是 0 或負數時，表示沒有脈波：停在目前的角度，直到再收到脈寬。

### 負載力矩

在「正負號」填 `-`，就會多一個輸入 `t1`（N·m），阻擋角度增加的負載是正值，和馬達相同。填 `--` 或 `-+` 等可以有多個負載。

轉速和力矩成一條直線，兩端是沒有負載時的速度上限，以及轉速為 0 的堵轉力矩：

`轉速 = 速度上限 × (1 − 阻擋的力矩 / 堵轉力矩)`

| 負載 | 轉動時 | 停在目標時 |
|---|---|---|
| 阻擋，小於堵轉力矩 | 變慢 | 不動 |
| 阻擋，等於堵轉力矩 | 停住，負載變小後繼續轉 | 不動 |
| 超過堵轉力矩 | 被往回推，轉速依同一條直線 | 被推離目標，負載變小後自行轉回 |
| 順著轉動的方向 | 比速度上限快 | 和上面相同，只看大小 |

例如速度上限 2 rad/s、堵轉力矩 0.2 N·m、負載 0.05 N·m 時，轉速是 2 × (1 − 0.25) = 1.5 rad/s。

- 負載推到角度上下限時停住，也就是把上下限當成機構的端點。
- 負載可以由角度計算，例如水平伸出的臂是 `重量 × 臂長 × cos(角度)`，扭轉彈簧是 `勁度 × 角度`。角度接回負載不會形成代數迴路。
- 沒有脈波時，同樣能承受堵轉力矩以內的負載；被推開後停在新的位置，不會轉回。
- 沒有負載的輸入時，計算方式和結果與沒有這項功能之前完全相同。

這是簡化的模型，使用時留意：

- **負載的慣量沒有計入**：轉速隨負載立即改變。臂很重或很長時，實際的加速較慢，也可能過衝。
- **停在目標時完全不偏移**。實體要有少許偏差才會出力，因此承受負載時會略為下垂。
- **能不能被推動要看實體**：減速比大的齒輪組有摩擦，可能比堵轉力矩更難推動，順著轉動的負載也不一定會使它變快。沒有脈波或沒有供電時，許多伺服機其實會放鬆，承受的力矩較小。
- 摩擦的方向和轉動相反，不能以固定正負號的力矩表示。
- 速度上限與堵轉力矩須是相同電壓的數值。長時間接近堵轉會使實體過熱，模型不會提示；選用時應留餘裕。

### 使用時注意

- **沒有包含**加速與減速、過衝、齒輪間隙與停止時的抖動，讀取脈波本身需要的時間也沒有計入。需要較平緩的動作時，可以在後面接[轉移函數](continuous.md#轉移函數-transfer_function)。
- **死區的假設**：開始轉動後會準確到達目標。有些伺服機停在死區的邊緣，此時實際的角度會差一個死區以內。
- **以上的行為和參數都沒有和實體比對。** 使用實體的數值時，須由量測修正。
- 沒有負載力矩的輸入時，角度由公式直接計算，準確度和求解器無關；有的時候由求解器積分，定步長最多晚一步才發現開始被推動。變步長求解器會停在每次更新、到達與開始被推動的時刻。
- 定步長時，步長應能整除更新週期與偏移；否則延到更新時刻之後的第一個步長才讀取。
- 輸入的影響要到下一個時間步才出現，因此接成回授時不會形成代數迴路。
- 脈寬的來源寫明單位（例如 `1500 us`）時會檢查是否為時間；只填數字時，檢查模型會提示無法核對，請確認數值以秒計算。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體，不是控制器。

執行中可以調整更新週期、更新偏移與初始角度以外的參數。新的速度與堵轉力矩由下一個時間步開始使用，其餘在下一次更新時生效，角度都不會跳動。

## 例子

### 沒有負載

0.11 s 時脈寬由 1.5 ms 變成 2 ms。0.12 s 的更新才讀到，再以每秒 300° 轉 45°，因此在 0.27 s 到達。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
pulse = model.add(
    "labcontrol.sources.step",
    "脈寬",
    {"step_time": 0.11, "initial_value": 0.0015, "final_value": 0.002},
)
servo = model.add(
    "labcontrol.actuators.position_servo",
    "伺服機",
    {"max_speed": Quantity(300, "deg/s"), "dead_band": Quantity(5, "us")},
)
scope = model.add("labcontrol.output.scope", "紀錄")
model.connect((pulse, "y"), (servo, "u"))
model.connect((servo, "y"), (scope, "u1"))

with Simulation(compile_model(model), step="0.01") as simulation:
    simulation.run("0.3")
record = simulation.result["紀錄"]
for k in (11, 12, 17, 22, 27, 30):
    degrees = record.series[0].values[k] * 57.29578
    print(f"{record.time[k]:.2f} s：{degrees:.1f}°")
```

輸出：

```text
0.11 s：0.0°
0.12 s：0.0°
0.17 s：15.0°
0.22 s：30.0°
0.27 s：45.0°
0.30 s：45.0°
```

### 舉起一支臂

長 10 cm、質量 100 g 集中在末端的臂，由水平舉到 60°。重力矩是 0.1 × 9.80665 × 0.1 × cos(角度)，水平時約 0.098 N·m，是堵轉力矩 0.15 N·m 的 65%，因此開始時較慢，越接近垂直越快。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
pulse = model.add("labcontrol.sources.constant", "脈寬", {"value": 0.002})
servo = model.add(
    "labcontrol.actuators.position_servo",
    "伺服機",
    {
        "angle_high": Quantity(60, "deg"),
        "max_speed": Quantity(300, "deg/s"),
        "signs": "-",
        "stall_torque": 0.15,
    },
)
cosine = model.add("labcontrol.math.function", "餘弦", {"function": "cos"})
weight = model.add(
    "labcontrol.math.gain", "重力矩", {"gain": Quantity(0.1 * 9.80665 * 0.1, "N*m")}
)
scope = model.add("labcontrol.output.scope", "紀錄")
model.connect((pulse, "y"), (servo, "u"))
model.connect((servo, "y"), (cosine, "u"))
model.connect((cosine, "y"), (weight, "u"))
model.connect((weight, "y"), (servo, "t1"))
model.connect((servo, "y"), (scope, "u1"))

with Simulation(compile_model(model), step="0.01") as simulation:
    simulation.run("0.6")
record = simulation.result["紀錄"]
for k in range(0, 61, 10):
    degrees = record.series[0].values[k] * 57.29578
    print(f"{record.time[k]:.1f} s：{degrees:.1f}°")
```

輸出：

```text
0.0 s：0.0°
0.1 s：10.5°
0.2 s：21.7°
0.3 s：34.4°
0.4 s：49.8°
0.5 s：60.0°
0.6 s：60.0°
```

沒有負載時只需要 0.2 s。

使用 SG90 典型值的模型見[範例](../../examples/README.md#sg90-位置響應-sg90_positionlcmodel)。
