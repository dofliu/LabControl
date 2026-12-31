# 電路元件

類型代號都以 `labcontrol.electrical.` 開頭，在模組面板的「電氣與馬達」。目前有電阻、電感、串聯的電阻與電感、電容、有內阻的電源，以及 H 橋。

## 共同規則

- **電壓都是對地的電壓**，接地是 0 V。
- **電阻與電感**接在兩點之間：輸入兩端的電壓 `a`、`b`，輸出由 `a` 流到 `b` 的電流。`b` 不接時接地。
- **電容與電源**代表電路中的一點：輸入流進與流出這一點的電流，輸出這一點的電壓。
- **H 橋**接在電源與負載之間：輸入電源的電壓與負載的電流，輸出負載的電壓與電源的電流。
- **正負號**：每個電流在參數「正負號」填一個符號，流入填「＋」，流出填「－」。同一個電流接到 `b` 端的電容用「＋」，接到 `a` 端的電容或電源用「－」。
- **兩種元件交替連接**。電感與電容的輸出只由自己的狀態決定，因此接成一圈不會形成代數迴路。
- **電路必須照這個方向列出來**，不能像畫電路圖一樣任意連接；直接接不起來的情形見[替代做法](#不能直接連接時)。
- **求解器**：定步長的步長應明顯小於最小的時間常數（`RC`、`L/R`）與振盪週期。數值相差很大時（例如很小的電容接上慢速的機構），使用變步長的 `radau`。
- 元件都是理想的：數值不隨溫度、頻率、電壓與電流改變，沒有電感的飽和，也沒有電容的漏電與耐壓限制。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

## 電阻 `resistor`

`i = (a − b) / R`，發熱功率 `R i²`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 電阻值 | 100 Ω | 必須大於 0；可以輸入 `4.7 kohm` |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power` |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 兩端的電壓（V）；`b` 可以不接，視為接地 |
| 輸出 `i` | 由 `a` 到 `b` 的電流（A） |
| 輸出 `power` | 電阻轉成熱的功率（W），選用 |

選擇電阻的額定功率時，開啟 `heat` 看最大值與平均值。

## 電感 `inductor`

`L di/dt = a − b`。沒有電阻的理想電感；兩端的平均電壓不是 0 時，電流會一直增加。實際的線圈請用[串聯的電阻與電感](#串聯的電阻與電感-series_rl)。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `inductance` | 電感值 | 0.01 H | 必須大於 0；可以輸入 `470 uH` |
| `initial_current` | 初始電流 | 0 A | 由 `a` 到 `b` 為正 |

輸入 `a`、`b` 是兩端的電壓（V），`b` 可以不接；輸出 `i` 是電流（A）。

## 串聯的電阻與電感 `series_rl`

`L di/dt = a − b − R i`。用於線圈、繞組與濾波電感，時間常數是 `L / R`，最後的電流是 `(a − b) / R`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 電阻值 | 1 Ω | 0 以上；同一條線路上串聯的電阻都加在這裡 |
| `inductance` | 電感值 | 0.01 H | 必須大於 0 |
| `initial_current` | 初始電流 | 0 A | 由 `a` 到 `b` 為正 |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power`（W），是電阻的 `R i²` |

輸入 `a`、`b` 是兩端的電壓（V），`b` 可以不接；輸出 `i` 是電流（A）。

電感不會讓電流瞬間變成 0。以開關切斷線圈時，須另外表示電流的去路（例如飛輪二極體），這裡沒有包含二極體與個別的開關；以 PWM 驅動線圈時用 [H 橋](#h-橋-h_bridge)的平均值。

## 電容 `capacitor`

`C dv/dt = 流入的電流總和`。一端接地。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `capacitance` | 電容值 | 0.0001 F | 必須大於 0；可以輸入 `10 uF` |
| `signs` | 正負號 | `+` | 每個電流一個 `+` 或 `-`，最多 32 個；流入為 `+`。沒有電流輸入時留空 |
| `initial_voltage` | 初始電壓 | 0 V | |

| 埠 | 內容 |
|---|---|
| 輸入 `i1`、`i2`… | 電流（A），個數由正負號決定，都必須連接 |
| 輸出 `v` | 對地的電壓（V） |

執行中改變電容值時電壓不變，電荷會跳變，這不是真實的物理過程；改變電感值時，電流不變而磁通跳變，也相同。

## 有內阻的電源 `source`

`端電壓 = 沒有負載時的電壓 + 內阻 × 流入的電流總和`。負載的電流是流出，用「－」，因此負載愈大端電壓愈低；馬達煞車或充電時電流反向，端電壓上升。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `voltage` | 沒有負載時的電壓 | 12 V | `external` 開啟時不使用 |
| `resistance` | 內阻 | 0.1 Ω | 0 是理想的電源。包含電池、導線與接點的電阻 |
| `signs` | 正負號 | `-` | 每個電流一個符號，流出為 `-`。不計算電流時留空 |
| `external` | 電壓由輸入決定 | 否 | 開啟後多一個輸入 `e`，用於正弦、方波與可調的電源 |

| 埠 | 內容 |
|---|---|
| 輸入 `e` | 沒有負載時的電壓（V），方塊圖上標示 `E`；選用，有的時候必須連接 |
| 輸入 `i1`、`i2`… | 電流（A），個數由正負號決定，都必須連接 |
| 輸出 `v` | 端電壓（V） |

- 內阻可以由兩次量測估計：`內阻 = 端電壓的差 ÷ 電流的差`。
- 沒有電流上限，也沒有包含電量與電壓隨電量下降。一般的電源供應器不能吸收反向的電流，這裡也沒有限制，結果出現反向電流時須自行判斷。
- 內阻大於 0 時，端電壓在同一時刻受電流影響。電流來自電感或馬達時沒有問題；來自電阻時會形成代數迴路，見下一節。執行中不能把內阻在 0 與大於 0 之間切換。

## H 橋 `h_bridge`

以占空比改變負載的電壓與方向，例如馬達驅動器。使用**一個 PWM 週期的平均值**：

- 輸出電壓 `v = d Vs − R i`，`d` 是限制後的占空比
- 電源電流 `i_supply = d i`
- 發熱功率 `R i²`，因此 `Vs × i_supply = v × i + R i²`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 導通電阻 | 0.1 Ω | 電流經過的**兩個**開關相加，0 是理想的開關。資料手冊只列一個開關時須乘以 2 |
| `maximum` | 最大占空比 | 1 | 大於 0、不超過 1，正反方向相同；可以輸入 `95 %`。有些驅動器不能一直導通 |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power` |

| 埠 | 內容 |
|---|---|
| 輸入 `duty` | 占空比，-1 到 1，負值是反向；超出最大占空比時停在限制值 |
| 輸入 `supply` | 電源電壓（V），接電源或電容的 `v` |
| 輸入 `i` | 負載電流（A），接負載的 `i` |
| 輸出 `v` | 輸出電壓（V），是負載兩端的電壓差；接負載的 `a`，`b` 不接 |
| 輸出 `i_supply` | 向電源取用的電流（A），接電源或電容，正負號用「－」；負值是送回電源 |
| 輸出 `limited` | 占空比超出限制時為真（布林），方塊圖上標示「受限」 |
| 輸出 `power` | 開關的導通損失（W），選用 |

三個輸入都必須連接。

- **占空比的換算**：控制器的輸出是電壓時，除以電源電壓得到占空比。驅動器以方向腳位加上 0 到 1 的 PWM 控制時，反向取負值；以單一 PWM 控制、50% 是停止的驅動器，`d = 2 × PWM − 1`。
- **占空比 0 是煞車**，負載經兩個開關短路，不是放開讓馬達滑行。
- **漣波**：電流的漣波沒有出現在結果中。由 0 切換到電源電壓的驅動方式，峰對峰值約為 `Vs |d| (1 − |d|) / (L f)`，`f` 是切換的頻率；50% 是停止的驅動方式較大。漣波應遠小於平均電流，結果才接近實際的平均值；漣波也使線圈的發熱比這裡的結果多。
- **電流是連續的**：續流時也經過導通的開關，因此電流可以反向。以二極體續流的驅動器在電流很小時會中斷，輸出電壓比這裡高，沒有包含。
- **電源端須有足夠的電容**。這裡的電源電流是平均值；沒有電容時，電源內阻與長導線上的壓降與發熱會比結果大。
- **減速時電流可能送回電源**，使電壓上升。要看上升多少，把電源換成電容；一般的電源供應器不能吸收這個電流。
- 沒有包含切換損失、死區時間、驅動器本身的耗電、電流限制與過熱保護。開關使用雙極性電晶體的驅動器（例如 L298）壓降不和電流成正比，只能以工作電流附近的 `壓降 ÷ 電流` 近似，電流改變很多時不準確。
- 負載是電阻時，導通電阻與電源內阻都會形成代數迴路。把導通電阻設為 0、加到負載的電阻值；電源則使用沒有內阻的，或以一個電阻表示內阻，接到電源端的電容。執行中不能把導通電阻在 0 與大於 0 之間切換。

### 例子

12 V、內阻 0.4 Ω 的電源，經導通電阻 0.4 Ω 的 H 橋，以占空比 0.5 供電給 1 Ω、3 mH 的線圈。內阻由負載側看是 `0.5² × 0.4 = 0.1 Ω`，因此穩態電流是 `0.5 × 12 / 1.5 = 4 A`，電源只供應 2 A。電源的 22.4 W 等於線圈的 16 W 加上開關的 6.4 W。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
duty = model.add("labcontrol.sources.constant", "占空比", {"value": Quantity(50, "%")})
source = model.add("labcontrol.electrical.source", "電源", {"voltage": 12, "resistance": 0.4})
bridge = model.add("labcontrol.electrical.h_bridge", "H 橋", {"resistance": 0.4, "heat": True})
coil = model.add(
    "labcontrol.electrical.series_rl",
    "線圈",
    {"resistance": 1, "inductance": Quantity(3, "mH"), "heat": True},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 6})
model.connect((duty, "y"), (bridge, "duty"))
model.connect((source, "v"), (bridge, "supply"))
model.connect((bridge, "v"), (coil, "a"))
model.connect((coil, "i"), (bridge, "i"))
model.connect((bridge, "i_supply"), (source, "i1"))
wanted = {
    "電源電壓": (source, "v"),
    "電源電流": (bridge, "i_supply"),
    "輸出電壓": (bridge, "v"),
    "線圈電流": (coil, "i"),
    "線圈發熱": (coil, "power"),
    "開關發熱": (bridge, "power"),
}
for i, port in enumerate(wanted.values(), 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.00005") as simulation:
    simulation.run("0.03")
for text, series in zip(wanted, simulation.result["紀錄"].series, strict=True):
    print(f"{text}：開始 {series.values[0]:.2f}，最後 {series.values[-1]:.2f} {series.unit}")
```

輸出：

```text
電源電壓：開始 12.00，最後 11.20 V
電源電流：開始 0.00，最後 2.00 A
輸出電壓：開始 6.00，最後 4.00 V
線圈電流：開始 0.00，最後 4.00 A
線圈發熱：開始 0.00，最後 16.00 W
開關發熱：開始 0.00，最後 6.40 W
```

## 不能直接連接時

下列接法會形成代數迴路，或沒有元件可以算出中間的電壓。檢查模型會指出迴路經過哪些元件；換成右邊的做法後，結果和原來的電路相同，除非另外註明。

| 原來的電路 | 做法 |
|---|---|
| 兩個電阻串聯 | 合併成一個，電阻值相加。需要中間的電壓時，用增益由電流計算壓降 |
| 電阻和線圈串聯 | 把電阻加到「串聯的電阻與電感」的電阻值 |
| 兩個電感串聯 | 合併成一個，電感值與電阻值分別相加 |
| 兩個電容並聯 | 合併成一個，電容值相加，兩邊的電流都接上 |
| 兩個電容串聯 | 沒有初始電壓、中間也沒有接其他元件時，合併成 `C1 C2 / (C1 + C2)` |
| H 橋接電阻負載 | H 橋的導通電阻設為 0，加到負載的電阻值，電源使用沒有內阻的，或以一個電阻表示內阻，接到電源端的電容 |
| 有內阻的電源接電阻或電容 | 電源改用常數（理想的電壓），內阻加到電阻值，或以一個電阻接到電容 |
| 分壓電阻 `R1`（接電源 `E`）與 `R2`（接地），再接其他負載 | 用一個電源表示：電壓 `E R2 / (R1 + R2)`，內阻 `R1 R2 / (R1 + R2)` |
| 電流流進接地的電阻，要得到電壓，例如量測電流的電阻 | 用電源表示：電壓 0 V、內阻是該電阻、正負號用「＋」 |
| 電容不接地，例如高通濾波器 `電源 → C → R → 地` | 串聯的順序不影響電流：改成 `電源 → R → C → 地`。電阻上的電壓是電源減去電容電壓 |
| 三個以上的電阻接在同一點，而且該點沒有電容 | 先用分壓的公式化簡；或在該點加上實際存在的電容（這會改變電路，須用很小的步長或 `radau`，並確認電容值對結果的影響） |

## 例子

12 V、內阻 0.5 Ω 的電源，經線圈（1.5 Ω、2 mH）供電給 100 µF 的電容與 10 Ω 的負載。穩態時總電阻是 12 Ω，因此電流是 1 A、端電壓 11.5 V、負載電壓 10 V、負載發熱 10 W。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
source = model.add(
    "labcontrol.electrical.source", "電源", {"voltage": 12, "resistance": Quantity(500, "mohm")}
)
coil = model.add(
    "labcontrol.electrical.series_rl",
    "線圈",
    {"resistance": 1.5, "inductance": Quantity(2, "mH")},
)
cap = model.add(
    "labcontrol.electrical.capacitor", "電容", {"capacitance": Quantity(100, "uF"), "signs": "+-"}
)
load = model.add("labcontrol.electrical.resistor", "負載", {"resistance": 10, "heat": True})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 4})
model.connect((source, "v"), (coil, "a"))
model.connect((cap, "v"), (coil, "b"))
model.connect((coil, "i"), (source, "i1"))
model.connect((coil, "i"), (cap, "i1"))
model.connect((cap, "v"), (load, "a"))
model.connect((load, "i"), (cap, "i2"))
for i, port in enumerate(((source, "v"), (cap, "v"), (coil, "i"), (load, "power")), 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.00001") as simulation:
    simulation.run("0.02")
for series, text in zip(
    simulation.result["紀錄"].series, ("端電壓", "負載電壓", "電流", "發熱功率"), strict=True
):
    print(f"{text}：最大 {series.values.max():.2f}，最後 {series.values[-1]:.2f} {series.unit}")
```

輸出：

```text
端電壓：最大 12.00，最後 11.50 V
負載電壓：最大 12.45，最後 10.00 V
電流：最大 2.11，最後 1.00 A
發熱功率：最大 15.51，最後 10.00 W
```
