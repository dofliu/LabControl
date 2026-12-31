# 熱元件

類型代號都以 `labcontrol.thermal.` 開頭，在模組面板的「流體與熱」。目前有熱容、熱阻、對流與輻射，以及加熱器。

## 共同規則

- **熱容**是儲存熱的物體：輸入流進與流出的熱流（W），輸出溫度。
- **熱阻、對流與輻射**接在兩個溫度之間：輸入兩端的溫度 `a`、`b`，輸出由 `a` 流到 `b` 的熱流，`b` 較熱時是負值。溫度沒有合理的預設值，因此**兩端都必須連接**。
- **加熱器**輸入導通的比例或電壓，輸出產生的熱流。
- **室溫**使用「常數」，數值填 `25 degC`。
- **正負號**：每個熱流在熱容的參數「正負號」填一個符號，流入填「＋」，流出填「－」。同一個熱流接到 `b` 端的熱容用「＋」，接到 `a` 端的熱容用「－」。
- **兩種元件交替連接**。溫度只由熱容的狀態決定，因此接成一圈不會形成代數迴路。直接接不起來的情形見[替代做法](#不能直接連接時)。
- **求解器**：定步長的步長應明顯小於最小的時間常數 `R C`。小零件接上大物體時相差很大，使用變步長的 `radau`。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

**溫度的單位。** 計算與訊號一律使用 K（25 °C 是 298.15 K）。輸入時寫 `25 degC`；**只填 `25` 會當成 25 K，也就是 -248 °C**。檢查模型時會提示來源沒有指定單位，但仍可執行；只填負值時，執行後會指出低於絕對零度。要以 °C 顯示時，把操作面板元件的「換算單位」設為 `degC`。熱阻與比熱使用溫度的差，1 K 和 1 °C 的差相同，因此手冊的 `°C/W` 填成 `K/W`，數值不變。

## 熱容 `capacity`

`C dT/dt = 流入的熱流總和`，整個物體的溫度相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizing` | 大小的表示方式 | `total` | `total` 是整個物體的熱容；`mass` 是質量與比熱，`C = m c` |
| `capacity` | 熱容值 | 500 J/K | 以整個物體的熱容表示時使用，必須大於 0 |
| `mass` | 質量 | 0.5 kg | 以質量與比熱表示時使用，必須大於 0 |
| `specific_heat` | 比熱 | 900 J/(kg·K) | 以質量與比熱表示時使用。約略值：鋁 900、鋼 480、銅 385、水 4180；其他材料與精確的計算須查資料 |
| `signs` | 正負號 | `+-` | 每個熱流一個 `+` 或 `-`，最多 32 個；流入為 `+`。沒有熱流輸入時留空 |
| `initial_temperature` | 初始溫度 | 293.15 K（20 °C） | 必須高於 0 K；可以輸入 `20 degC` |

| 埠 | 內容 |
|---|---|
| 輸入 `q1`、`q2`… | 熱流（W），個數由正負號決定，都必須連接；可以直接接電阻、馬達等元件的發熱功率 |
| 輸出 `t` | 溫度（K） |

- **整個物體的溫度相同**是近似。物體內部的熱阻（約 `厚度 ÷ (熱傳導係數 × 面積)`）遠小於表面散熱的熱阻，例如十分之一以下時才適合；否則分成幾個熱容，中間接熱阻。
- 水等流體須攪拌均勻才符合。沒有包含熔化、沸騰等相變，水超過 100 °C 仍會繼續升溫。
- 固定的熱流持續流出時，溫度可能低於絕對零度，這時停止模擬並說明原因。
- 執行中改變熱容時溫度不變，儲存的熱會跳變，這不是真實的物理過程。

## 熱阻 `resistance`

`q = (a − b) / R`，用於固體的傳導，以及資料手冊以 °C/W 表示的熱阻。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizing` | 大小的表示方式 | `total` | `total` 是熱阻值；`plate` 是平板，`R = 厚度 / (熱傳導係數 × 截面積)` |
| `resistance` | 熱阻值 | 1 K/W | 以熱阻值表示時使用，必須大於 0 |
| `thickness` | 厚度 | 0.01 m | 熱流方向的長度，必須大於 0；可以輸入 `2 mm` |
| `area` | 截面積 | 0.01 m² | 和熱流垂直的面積，必須大於 0 |
| `conductivity` | 熱傳導係數 | 0.2 W/(m·K) | 必須大於 0；預設約是塑膠，鋁約 200 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 兩端的溫度（K），都必須連接 |
| 輸出 `q` | 由 `a` 到 `b` 的熱流（W） |

平板假設熱只往厚度的方向流動。兩個零件的接觸面另有熱阻，通常須加上導熱墊或導熱膏的數值。

## 對流與輻射 `convection`

`q = A [h (a − b) + ε σ (a⁴ − b⁴)]`，`a` 是表面、`b` 是周圍的流體，`σ` = 5.670 × 10⁻⁸ W/(m²·K⁴)。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `coefficient` | 對流係數 | 10 W/(m²·K) | 0 以上；`external` 開啟時不使用 |
| `area` | 表面積 | 0.01 m² | 接觸流體的全部面積，必須大於 0 |
| `emissivity` | 放射率 | 0 | 0 到 1；0 是不計算輻射。塗漆與塑膠約 0.9，光亮的金屬約 0.1 以下 |
| `external` | 對流係數由輸入決定 | 否 | 開啟後多一個輸入 `h`，用於會改變的風扇 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 表面與流體的溫度（K），都必須連接 |
| 輸入 `h` | 對流係數（W/(m²·K)），選用，有的時候必須連接；不可小於 0 |
| 輸出 `q` | 由表面到流體的熱流（W），是對流與輻射的和 |

- **對流係數是最不確定的數值**：靜止的空氣約 2 到 25，風扇約 25 到 250，水更大。它隨形狀、方向、風速與溫差改變，這裡使用固定的數值，最好由量測的冷卻曲線估計：只有對流時，時間常數是 `C / (h A)`。
- 量測得到的對流係數可能已經包含輻射，這時放射率保持 0，避免重複計算。
- 輻射假設周圍的牆壁和流體溫度相同，而且遠大於這個表面。室溫附近、放射率 0.9 時，輻射相當於對流係數約 5 W/(m²·K)，和靜止空氣的對流差不多，不可忽略。

## 加熱器 `heater`

電阻值固定的加熱器，電能全部變成熱。

- **導通比例**：`q = d × 額定功率`，`d` 停在 0 到 1 之間。用於繼電器、固態繼電器與 PWM，電源是額定電壓。
- **電壓**：`q = 額定功率 × (v / 額定電壓)²`，用於可調的直流電源；反接時電流相反，仍然發熱。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `mode` | 驅動方式 | `ratio` | `ratio` 是導通比例（開關或 PWM）；`voltage` 是電壓 |
| `rated_power` | 額定功率 | 50 W | 額定電壓時的功率，必須大於 0 |
| `rated_voltage` | 額定電壓 | 12 V | 必須大於 0；交流電使用有效值。電阻值是 `額定電壓² ÷ 額定功率` |

| 埠 | 內容 |
|---|---|
| 輸入 `drive` | 導通比例（0 到 1）或電壓（V），必須連接 |
| 輸出 `q` | 產生的熱流（W），接到熱容，正負號用「＋」 |
| 輸出 `i` | 電流（A）；比例控制時是一個週期的平均值，不是導通時的電流 |
| 輸出 `limited` | 比例超出 0 到 1 時為真（布林），方塊圖上標示「受限」；只有比例控制才有 |

- **PWM 不可以用平均電壓計算**。50% 的 PWM 產生一半的功率；把平均電壓（額定的一半）接到「電壓」的加熱器，只會得到四分之一。接 [H 橋](electrical.md#h-橋-h_bridge)時，把占空比同時接到加熱器的比例，而不是把 H 橋的輸出電壓接過來。
- 加熱器只能加熱，比例小於 0 時功率是 0。控制器的輸出下限應設為 0，並開啟抗積分飽和。
- 要看開關的溫度起伏時，輸入 0 與 1 的訊號（例如「脈衝」或「遲滯」）；週期遠小於時間常數時，直接用比例較快，平均溫度相同。
- 加熱器本身有質量，溫度會慢一點才上升。需要時加上一個小的熱容，再以熱阻接到物體。
- 電阻值不隨溫度改變；鎢絲與 PTC 加熱器不適用。沒有過熱保護：**實體的加熱器必須另有不依賴軟體的過熱保護**，例如溫度保險絲。

## 不能直接連接時

| 原來的系統 | 做法 |
|---|---|
| 兩個熱阻串聯 | 合併成一個，熱阻值相加 |
| 熱阻接對流（例如保溫層的外面） | 合併成一個熱阻：`R + 1 / (h A)`。要計算輻射或外面的溫度時，在中間加上保溫層或外殼實際的熱容 |
| 兩個散熱的路徑並聯 | 各用一個元件，兩個熱流都接到熱容 |
| 兩個物體緊密接觸，溫度相同 | 合併成一個熱容，熱容值相加 |
| 固定溫度的物體（室溫、冰水、恆溫槽） | 用「常數」或其他訊號源，不使用熱容 |
| 加熱器直接加熱已知的功率 | 用「常數」輸入 W，接到熱容 |

流動的液體帶走的熱沒有對應的元件，可以由「乘除」計算：`流量 × 密度 × 比熱 × 溫差`。

## 例子

### 加熱塊的溫度上升與冷卻

40 W 的加熱器裝在 0.2 kg 的鋁塊，表面積 0.02 m²，加熱 40 分鐘後斷電。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
room = model.add("labcontrol.sources.constant", "室溫", {"value": Quantity(25, "degC")})
switch = model.add(
    "labcontrol.sources.step",
    "開關",
    {"initial_value": 1, "final_value": 0, "step_time": 2400},
)
heater = model.add("labcontrol.thermal.heater", "加熱器", {"rated_power": 40})
block = model.add(
    "labcontrol.thermal.capacity",
    "鋁塊",
    {
        "sizing": "mass",
        "mass": Quantity(200, "g"),
        "specific_heat": 900,
        "initial_temperature": Quantity(25, "degC"),
    },
)
loss = model.add(
    "labcontrol.thermal.convection",
    "散熱",
    {"coefficient": 10, "area": Quantity(200, "cm**2"), "emissivity": 0.9},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
model.connect((switch, "y"), (heater, "drive"))
model.connect((heater, "q"), (block, "q1"))
model.connect((block, "t"), (loss, "a"))
model.connect((room, "y"), (loss, "b"))
model.connect((loss, "q"), (block, "q2"))
model.connect((block, "t"), (scope, "u1"))
model.connect((loss, "q"), (scope, "u2"))

with Simulation(compile_model(model), step="1") as simulation:
    simulation.run("4800")
temperature, heat = simulation.result["紀錄"].series
print("時刻　溫度 °C　散熱 W")
for second in (0, 60, 600, 1200, 2400, 3000, 4800):
    print(f"{second:4} s　{temperature.values[second] - 273.15:.1f}　{heat.values[second]:.1f}")
```

輸出：

```text
時刻　溫度 °C　散熱 W
   0 s　25.0　0.0
  60 s　37.7　4.0
 600 s　104.0　28.4
1200 s　124.5　37.3
2400 s　130.0　39.9
3000 s　58.0　10.8
4800 s　26.4　0.4
```

- 用手核對一開始的斜率：`40 W ÷ (0.2 × 900) = 0.222 K/s`，60 s 約上升 13 °C。
- 加熱 40 分鐘後散熱接近 40 W，溫度幾乎不再上升。
- 不計算輻射時，最後會到 `25 + 40 ÷ (10 × 0.02) = 225 °C`。放射率 0.9 時低了很多，因此高溫時不能忽略輻射。

### 遲滯控制的恆溫

50 W 的加熱器以「遲滯」控制：低於 58 °C 開啟，高於 62 °C 關閉。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
room = model.add("labcontrol.sources.constant", "室溫", {"value": Quantity(20, "degC")})
body = model.add(
    "labcontrol.thermal.capacity",
    "物體",
    {"capacity": 200, "initial_temperature": Quantity(20, "degC")},
)
loss = model.add("labcontrol.thermal.resistance", "散熱", {"resistance": 2})
switch = model.add(
    "labcontrol.nonlinear.hysteresis",
    "溫控開關",
    {
        "lower": Quantity(58, "degC"),
        "upper": Quantity(62, "degC"),
        "low_output": 1,
        "high_output": 0,
    },
)
heater = model.add("labcontrol.thermal.heater", "加熱器", {"rated_power": 50})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
model.connect((body, "t"), (switch, "u"))
model.connect((switch, "y"), (heater, "drive"))
model.connect((heater, "q"), (body, "q1"))
model.connect((body, "t"), (loss, "a"))
model.connect((room, "y"), (loss, "b"))
model.connect((loss, "q"), (body, "q2"))
model.connect((body, "t"), (scope, "u1"))
model.connect((heater, "q"), (scope, "u2"))

with Simulation(compile_model(model), step="1", solver="rk45") as simulation:
    simulation.run("1000")
record = simulation.result["紀錄"]
temperature, heat = (series.values for series in record.series)
steady = record.time > 400
print(f"溫度 {temperature[steady].min() - 273.15:.2f} 到 {temperature[steady].max() - 273.15:.2f} °C")
changes = record.time[1:][(heat[1:] != heat[:-1])]
print("切換的時刻", "、".join(f"{t:.1f}" for t in changes[:5]), "s")
```

輸出：

```text
溫度 58.00 到 62.00 °C
切換的時刻 218.0、258.0、285.0、325.0、352.0 s
```

用手核對：時間常數是 200 × 2 = 400 s。第一次關閉在 `400 ln(100 / 58) = 217.9 s`；由 62 °C 冷卻到 58 °C 需要 `400 ln(42 / 38) = 40.0 s`，再加熱需要 `400 ln(62 / 58) = 26.7 s`。紀錄中的功率在切換後的下一個時間點才改變，因此列出的時刻最多晚 1 s。
