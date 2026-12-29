# 致動模組

類型代號都以 `labcontrol.actuators.` 開頭。

## 位置伺服 `position_servo`

以脈寬設定角度的伺服機，例如遙控模型用的舵機。輸入 `u` 是脈寬（s），輸出 `y` 是角度（rad），都是純量。

伺服機內部已有位置控制，因此輸入是「要轉到哪裡」，不是電壓。它不能當成一般的馬達做速度或電流控制。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `pulse_low` | 短脈寬 | 1 ms | 必須小於長脈寬 |
| `angle_low` | 短脈寬的角度 | -45° | 脈寬變長而角度變小時，把兩個角度對調 |
| `pulse_high` | 長脈寬 | 2 ms | |
| `angle_high` | 長脈寬的角度 | 45° | 不可和短脈寬的角度相同 |
| `lower` | 角度下限 | -90° | 機構或電路能到達的最小角度 |
| `upper` | 角度上限 | 90° | 機構或電路能到達的最大角度 |
| `max_speed` | 速度上限 | 5 rad/s | 必須大於 0；轉動時固定使用這個速度 |
| `dead_band` | 死區 | 0 s | 以脈寬表示。停止時，和目前角度的差距超過此值才會轉動 |
| `period` | 更新週期 | 20 ms | 至少 1 µs；50 Hz 的脈波是 20 ms |
| `offset` | 更新偏移 | 0 s | 第一次更新的時刻，必須小於更新週期 |
| `initial_angle` | 初始角度 | 0 | 必須在角度上下限以內 |

預設值只是方便開始的數值，不是特定產品的規格。角度可以輸入 `45 deg`，脈寬可以輸入 `500 us`。

### 計算方式

1. 在偏移、偏移 + 週期、偏移 + 2 × 週期……的時刻讀取脈寬。兩次更新之間的脈寬改變要等到下一次才會讀到，因此延遲在 0 到一個週期之間。
2. 換算角度：`目標 = angle_low + (angle_high - angle_low) × (u - pulse_low) / (pulse_high - pulse_low)`，再限制在角度上下限以內。脈寬超出短、長脈寬時，沿用同一條直線。
3. 停止時，目標和目前角度的差距（換算成脈寬）超過死區才開始轉動；剛好等於死區時不動。轉動中一律改用最新的目標。
4. 以速度上限等速轉到目標，到達後停住。

脈寬是 0 或負數時，表示沒有脈波：停在目前的角度，直到再收到脈寬。

### 使用時注意

- **沒有包含**加速與減速、過衝、齒輪間隙、負載力矩與停止時的抖動，讀取脈波本身需要的時間也沒有計入。負載力矩須和機構元件一起設計，留到物理建模的階段。需要較平緩的動作時，可以在後面接[轉移函數](continuous.md#轉移函數-transfer_function)。
- **死區的假設**：開始轉動後會準確到達目標。有些伺服機停在死區的邊緣，此時實際的角度會差一個死區以內。
- **以上的行為和參數都沒有和實體比對。** 使用實體的數值時，須由量測修正。
- 角度由公式直接計算，準確度和求解器無關。變步長求解器會停在每次更新與到達的時刻。
- 定步長時，步長應能整除更新週期與偏移；否則延到更新時刻之後的第一個步長才讀取。
- 輸入的影響要到下一個時間步才出現，因此接成回授時不會形成代數迴路。
- 脈寬的來源寫明單位（例如 `1500 us`）時會檢查是否為時間；只填數字時，檢查模型會提示無法核對，請確認數值以秒計算。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體，不是控制器。

執行中可以調整更新週期、更新偏移與初始角度以外的參數。新的速度由下一個時間步開始使用，其餘在下一次更新時生效，角度都不會跳動。

## 例子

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

使用 SG90 典型值的模型見[範例](../../examples/README.md#sg90-位置響應-sg90_positionlcmodel)。
