# 馬達

類型代號以 `labcontrol.motors.` 開頭，在模組面板的「電氣與馬達」。目前有直流馬達。

## 共同規則

- **馬達本身就是一個[慣量](mechanical.md#慣量-inertia)**：輸入力矩，輸出角速度與角度。[傳動](transmission.md)、[滑塊曲柄](linkage.md)與扭轉彈簧的接法和慣量相同，不必再接一個慣量。
- **負載的慣量**剛性地裝在軸上時，加到「轉子慣量」；經過傳動時由傳動算出折算慣量，接到 `added`。
- **力矩的正負號**：負載力矩用「－」，阻擋正轉的負載是正值。
- **電流**以流入馬達為正；負值是發電，送回驅動器與電源。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

## 直流馬達 `dc_motor`

永磁式的有刷直流馬達，磁場固定。

- `電感 × 電流的變化率 = 端電壓 − 電阻 × 電流 − K × 角速度`
- `(轉子慣量 + 折算慣量) × 角加速度 = K × 電流 + 各個力矩的總和 − 摩擦力矩`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 電樞電阻 | 2 Ω | 必須大於 0，包含電刷與導線 |
| `inductance` | 電樞電感 | 0.001 H | 必須大於 0；可以輸入 `0.6 mH` |
| `constant` | 馬達常數 | 0.05 N·m/A | `K`，必須大於 0；力矩常數或反電動勢常數，填其中一個，見下方 |
| `inertia` | 轉子慣量 | 5e-05 kg·m² | 必須大於 0；可以輸入 `500 g*cm**2` |
| `signs` | 正負號 | `-` | 每個力矩一個 `+` 或 `-`，最多 32 個；沒有力矩的輸入時留空 |
| `initial_angle` | 初始角度 | 0 rad | |
| `initial_speed` | 初始角速度 | 0 rad/s | 可以輸入 `3000 rpm` |
| `initial_current` | 初始電流 | 0 A | |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |
| `viscous` | 黏滯係數 | 0 N·m·s/rad | 和轉速成正比的摩擦力矩 |
| `static` | 靜摩擦力矩 | 0 N·m | 開始轉動所需的力矩；不可小於動摩擦力矩 |
| `kinetic` | 動摩擦力矩 | 0 N·m | 轉動時和轉速無關的摩擦力矩，例如電刷與軸承 |
| `outside` | 外加的摩擦力矩的輸入 | 否 | 開啟後多一個輸入 `friction`，用於傳動的損失與煞車 |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power` |

| 埠 | 內容 |
|---|---|
| 輸入 `v` | 端電壓（V），標示 `V`；接 [H 橋](electrical.md#h-橋-h_bridge)、電源或控制器，必須連接 |
| 輸入 `t1`、`t2`… | 力矩（N·m），標示 `T−` 或 `T+`，個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），標示 `J`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力矩（N·m），標示 `Tf`，選用；有的時候必須連接 |
| 輸出 `w`、`angle` | 角速度（rad/s）、角度（rad）；角度會一直累加 |
| 輸出 `i` | 電流（A） |
| 輸出 `acceleration` | 角加速度（rad/s²），選用；同一時刻受力矩影響，不受電壓影響 |
| 輸出 `power` | 電樞電阻的發熱功率 `R i²`（W），選用，不含摩擦的發熱 |

摩擦、停住與起動的規則和[慣量的摩擦](mechanical.md#摩擦)相同。

### 由資料手冊填入參數

| 資料手冊的項目 | 換算 |
|---|---|
| 力矩常數 `N·m/A`、`mN·m/A` | 直接填入 `constant` |
| 反電動勢常數 `V/krpm`、`mV/rpm` | 直接填入 `constant`，例如 `5 V/krpm`；和力矩常數是同一個數值，不必兩個都填 |
| 轉速常數 `Kv`（rpm/V） | 填它的倒數，例如 200 rpm/V 是 `0.005 V/rpm` |
| 堵轉電流 | `電阻 = 電壓 / 堵轉電流`，沒有列出電阻時使用 |
| 無載電流 | `動摩擦力矩 ≈ K × 無載電流`（黏滯係數填 0 時）；靜摩擦沒有資料時填相同的值 |
| 機械時間常數 `τm` | `轉子慣量 = τm K² / R`，沒有列出慣量時使用 |

沒有列出力矩常數時，可以由無載轉速計算：`K = (電壓 − 電阻 × 無載電流) / 無載角速度`。附減速機的馬達，列出的轉速與力矩常是減速後的輸出軸，填入前要先確認。

### 手算檢查

沒有黏滯摩擦時：

- 穩態電流 `(負載力矩 + 動摩擦力矩) / K`，穩態角速度 `(電壓 − 電阻 × 電流) / K`。
- 堵轉電流 `電壓 / 電阻`，堵轉力矩 `K × 堵轉電流`。由靜止直接加上電壓時，電流會接近堵轉電流，選擇電源與驅動器時要注意。
- 電氣時間常數 `L / R`，機械時間常數 `J R / K²`（`J` 包含折算慣量）。

### 使用時注意

- **步長**：定步長應明顯小於電氣時間常數 `L / R`，預設值是 0.5 ms，因此步長可以用 0.1 ms。模擬設定預設的 10 ms 會發散。電感很小而機構很慢時，使用變步長的 `radau`。
- **端電壓 0 V 是兩端短路**，馬達會煞車，不是斷電後滑行。沒有「開路」的狀態，需要時用[慣量](mechanical.md#慣量-inertia)表示。
- **線性化**：馬達轉動時角度一直增加，沒有平衡點，工作點請選「模擬到某個時刻」；也可以由轉速 0 的平衡點開始。有乾摩擦時的說明見[慣量的摩擦](mechanical.md#摩擦)。
- 執行中可以調整所有的數值，電流與轉速不會跳變。
- 沒有包含：電阻與磁鐵隨溫度的變化（溫度上升時電阻增加、`K` 下降）、電刷的固定壓降、鐵損、磁飽和、換向的漣波與齒槽力矩，也沒有電流與溫度的限制，結果超過額定值時須自行判斷。
- 有刷但磁場由線圈產生（他激、並激、串激）的馬達沒有包含。無刷馬達配合驅動器時，可以用直流的等效參數近似平均的轉速與電流。

## 例子

24 V 直接加在馬達上，0.5 秒時加上 0.1 N·m 的負載。摩擦力矩 0.005 N·m 需要 0.1 A，因此無載轉速是 `(24 − 0.2) / 0.05 = 476 rad/s`；加上負載後電流是 2.1 A，轉速是 `(24 − 4.2) / 0.05 = 396 rad/s`。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
volts = model.add("labcontrol.sources.constant", "電壓", {"value": Quantity(24, "V")})
load = model.add(
    "labcontrol.sources.step",
    "負載",
    {"final_value": Quantity(0.1, "N*m"), "step_time": 0.5},
)
motor = model.add(
    "labcontrol.motors.dc_motor",
    "馬達",
    {
        "resistance": 2,
        "inductance": Quantity(1, "mH"),
        "constant": Quantity(50, "mN*m/A"),
        "inertia": Quantity(500, "g*cm**2"),
        "static": 0.005,
        "kinetic": 0.005,
        "heat": True,
    },
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((volts, "y"), (motor, "v"))
model.connect((load, "y"), (motor, "t1"))
for i, name in enumerate(("w", "i", "power"), 1):
    model.connect((motor, name), (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.0001") as simulation:
    simulation.run("1")
record = simulation.result["紀錄"]
before = record.time.searchsorted(0.5) - 1
for text, series in zip(("轉速", "電流", "發熱功率"), record.series, strict=True):
    v = series.values
    print(f"{text}：最大 {v.max():.1f}，無載 {v[before]:.1f}，有載 {v[-1]:.1f} {series.unit}")
```

輸出：

```text
轉速：最大 476.0，無載 476.0，有載 396.0 rad/s
電流：最大 11.5，無載 0.1，有載 2.1 A
發熱功率：最大 264.1，無載 0.0，有載 8.8 W
```
