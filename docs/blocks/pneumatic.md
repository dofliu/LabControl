# 氣壓元件

類型代號都以 `labcontrol.pneumatic.` 開頭，在模組面板的「流體與熱」。目前有氣壓缸、氣壓閥與方向閥，用於壓縮空氣。水與油使用[流體元件](fluid.md)。

## 共同規則

- **壓力都是絕對壓力**，大氣是 101325 Pa（1.013 bar）。壓力表與調壓閥的讀值通常是表壓，**須先加上大氣壓力**：表壓 6 bar 填 7.013 bar。流體元件使用表壓，兩者的單位相同，檢查模型時無法分辨。
- **流量是質量流量**（kg/s），因為空氣的體積隨壓力改變。資料手冊的標準狀態流量（ANR）1 L/min 是 1.975e-5 kg/s。
- **氣壓缸**是儲存空氣的元件：輸入進出兩個氣室的流量與活塞的運動，輸出壓力與活塞的力。
- **氣壓閥與方向閥**接在兩個壓力之間，輸出流量，本身不儲存空氣，因此不能直接串聯。
- 氣壓缸的輸出只由自己的狀態決定，因此和閥、質量接成一圈不會形成代數迴路。
- 空氣視為理想氣體，溫度是固定的數值；同一個系統的元件應該填相同的溫度。
- **步長**：餘隙很小、閥很大時，氣室的壓力變化很快，兩端的壓力接近時更明顯。請使用變步長的 `rk45` 或 `radau`。使用 `rk4` 而步長太大時，壓力可能**停在錯誤的數值，看起來卻很平穩**：下方的例子把排氣改為和供氣相同的大小後，步長 0.5 ms 正確，1 ms 時排氣端多了 0.5 kPa，2 ms 時少了 3.5 kPa。使用定步長時，請把步長減半，確認結果不變。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。
- **不可用來判斷實際的設備是否安全**：供氣中的氣壓缸與殘留的壓力都可能突然動作，須依設備的安全規定洩壓與隔離。

## 氣壓缸 `cylinder`

活塞的兩側各有一個氣室。氣室 1 在沒有活塞桿的一側，進氣使活塞伸出；氣室 2 在活塞桿的一側。

- 體積：`V₁ = 餘隙₁ + A₁ s`，`V₂ = 餘隙₂ + A₂ (L − s)`，`s` 是伸出的長度，`L` 是行程。
- 壓力：`dp/dt = n (R T q − p dV/dt) / V`，`R` = 287.05 J/(kg·K)。
- 力：`f = (p₁ − p₀) A₁ − (p₂ − p₀) A₂`，`p₀` 是大氣壓力，伸出的方向為正。
- 面積：`A₁ = π D² / 4`，`A₂ = π (D² − d²) / 4`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `bore` | 缸徑 | 0.032 m | 活塞的直徑，必須大於 0；可以輸入 `32 mm` |
| `rod` | 桿徑 | 0.012 m | 0 以上，須小於缸徑 |
| `stroke` | 行程 | 0.1 m | 必須大於 0 |
| `retracted` | 縮回時的位置 | 0 m | 活塞完全縮回時，輸入 `x` 的數值 |
| `dead1` | 氣室 1 的餘隙 | 5e-6 m³ | 完全縮回時仍有的體積，包含閥到氣壓缸的管子，必須大於 0；可以輸入 `5 mL` |
| `dead2` | 氣室 2 的餘隙 | 5e-6 m³ | 完全伸出時仍有的體積，同上 |
| `signs1` | 氣室 1 的正負號 | `+` | 每個流量一個 `+` 或 `-`，流入為 `+`；留空表示封閉 |
| `signs2` | 氣室 2 的正負號 | `+` | 同上 |
| `initial_pressure1` | 氣室 1 的初始壓力 | 101325 Pa | 絕對壓力，0 以上 |
| `initial_pressure2` | 氣室 2 的初始壓力 | 101325 Pa | 同上 |
| `exponent` | 多變指數 | 1 | 1 到 1.4，見下方 |
| `temperature` | 空氣溫度 | 293.15 K | 可以輸入 `25 degC` |
| `atmosphere` | 大氣壓力 | 101325 Pa | 作用在活塞桿的截面 |

| 埠 | 內容 |
|---|---|
| 輸入 `q1_1`、`q1_2`… | 進出氣室 1 的流量（kg/s），個數由正負號決定；方塊圖上標示 `1+`、`1−` |
| 輸入 `q2_1`、`q2_2`… | 進出氣室 2 的流量（kg/s）；方塊圖上標示 `2+`、`2−` |
| 輸入 `x`、`v` | 活塞的位置（m）與速度（m/s），接「質量」的兩個輸出 |
| 輸出 `f` | 活塞的力（N），接「質量」的力，正負號用 `+` |
| 輸出 `p1`、`p2` | 兩個氣室的絕對壓力（Pa），接閥 |

- **活塞的質量、摩擦與行程終點**由[機械元件](mechanical.md)表示：負載與活塞的質量填在「質量」，油封的摩擦填在它的「固定的摩擦力」，兩端以「擋塊」限制。擋塊的位置是 `retracted` 與 `retracted + stroke`，力在「質量」用 `-`。
- **一定要有擋塊**。活塞可以超出行程一點（擋塊的變形），但主要時間步的體積只剩餘隙的一成時會停止並說明。
- `x` 與 `v` 必須來自同一個物體，否則壓力和位置不一致。
- **多變指數** `n`：1 是等溫，空氣有足夠的時間和缸壁交換熱，動作慢時適用；1.4 是絕熱，動作快時適用。實際在兩者之間，建議兩端各算一次，看結果相差多少。只有等溫時，`p V / (R T)` 剛好等於空氣的質量；大於 1 時溫度其實會改變，這裡沒有計算，流出的空氣仍使用固定的溫度。
- **單動氣壓缸**（彈簧復歸）：沒有供氣的一側以很大的氣壓閥通往大氣，彈簧用機械元件的「彈簧」。沒有活塞桿的一側留空是封閉的氣室，不是通大氣。
- **固定體積的儲氣筒**：`x` 與 `v` 都接 0 的常數，`dead1` 填儲氣筒的體積，`signs2` 留空，使用 `p1`。
- 沒有包含內部洩漏、終端的緩衝與管子內的壓力波。洩漏可以用一個很小的氣壓閥接在兩個氣室之間。

## 氣壓閥 `valve`

空氣流過閥、接頭或節流孔。兩端的絕對壓力比低於臨界值時，開口處到達聲速，再降低下游的壓力，流量也不會增加，稱為**阻塞流**。

令 `p₁` 是壓力較高的一端，`r` 是低壓與高壓的比：

- **C 與 b**（ISO 6358）：`q = C ρ₀ p₁ √(T₀ / T)`，`r > b` 時再乘以 `√(1 − ((r − b) / (1 − b))²)`。`ρ₀` = 1.185 kg/m³，`T₀` = 293.15 K。
- **面積**：等熵噴嘴 `q = 流量係數 × A p₁ √(2 γ / ((γ − 1) R T)) √(r^(2/γ) − r^((γ+1)/γ))`，`γ` = 1.4；`r` 低於 0.528 時使用 0.528 的流量。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizing` | 大小的表示方式 | `conductance` | `conductance`：資料手冊的 C 與 b；`area`：開口面積 |
| `conductance` | 聲速傳導係數 C | 1e-8 m³/(s·Pa) | 必須大於 0；可以輸入 `1 dm**3/(s*bar)`，和預設值相同 |
| `critical` | 臨界壓力比 b | 0.3 | 0 以上，小於 1 |
| `area` | 開口面積 | 5e-6 m² | 必須大於 0；以面積表示時使用 |
| `discharge` | 流量係數 | 0.8 | 必須大於 0；以面積表示時使用 |
| `temperature` | 空氣溫度 | 293.15 K | 上游的溫度 |
| `transition` | 轉換壓差 | 1000 Pa | 0 以上，見下方 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 兩端的絕對壓力（Pa）；`b` 可以不接，視為 101325 Pa 的大氣 |
| 輸入 `opening` | 開度，0 是全關、1 是全開，超出時停在界線；不接時全開。方塊圖上標示「開度」 |
| 輸出 `q` | 由 `a` 到 `b` 的質量流量（kg/s），反向時是負值 |

- 優先使用資料手冊的 C 與 b。只有孔徑時才用面積，流量係數是估計。
- **轉換壓差** `Δp₀`：壓差很小時改為和壓差成正比，用途和[流體的閥](fluid.md#閥與孔口-valve)相同。壓差是 `Δp₀` 的 10 倍時流量少 0.25%，100 倍時少 0.0025%。增加它可以使用較大的步長；0 是理想的公式。
- 流量和開度成正比；開度不影響臨界壓力比。
- 主要時間步的壓力小於 0 時會停止並說明，這通常是誤用了表壓。大於 0 的表壓無法分辨。

## 方向閥 `directional_valve`

控制雙動氣壓缸的閥，也就是五口的電磁閥或比例閥：命令是正時，供氣接到接口 1，接口 2 排氣；命令是負時相反；0 時全部關閉。每條通路的流量和[氣壓閥](#氣壓閥-valve)相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizing` | 大小的表示方式 | `conductance` | 和氣壓閥相同 |
| `conductance` | 聲速傳導係數 C | 1e-8 m³/(s·Pa) | 供氣通路全開時的數值 |
| `critical` | 臨界壓力比 b | 0.3 | |
| `area` | 開口面積 | 5e-6 m² | 供氣通路全開時的面積 |
| `discharge` | 流量係數 | 0.8 | |
| `temperature` | 空氣溫度 | 293.15 K | |
| `transition` | 轉換壓差 | 1000 Pa | |
| `exhaust` | 排氣的大小比例 | 1 | 排氣通路的 C 或面積是供氣的幾倍，必須大於 0 |
| `atmosphere` | 大氣壓力 | 101325 Pa | 排氣端的絕對壓力 |

| 埠 | 內容 |
|---|---|
| 輸入 `supply` | 供氣的絕對壓力（Pa），方塊圖上標示「供氣」 |
| 輸入 `p1`、`p2` | 兩個接口的絕對壓力（Pa），接氣壓缸的同名輸出 |
| 輸入 `command` | 命令，−1 到 1，超出時停在界線 |
| 輸出 `q1`、`q2` | 由接口流到氣室的流量（kg/s），排氣時是負值；接氣壓缸，正負號用 `+` |
| 輸出 `used` | 供氣的流量（kg/s），方塊圖上標示「供氣」；積分後就是用氣量 |

- **兩位的電磁閥**：命令只用 1 與 −1。三位中閉的閥再加上 0。
- **比例閥**：命令使用中間的數值，流量和命令成正比，沒有包含中位的死區與重疊；需要時在前面加上[死區](nonlinear.md)。
- **排氣節流調速**：在排氣端裝調速閥時，減小「排氣的大小比例」。排氣阻塞時，活塞的穩定速度約是 `R T C ρ₀ / A`（`C` 是排氣通路，`A` 是排氣那一側的面積），幾乎不受負載影響。
- 閥的切換需要時間時，在命令前面加上[轉移函數](continuous.md)。

## 例子

缸徑 32 mm、行程 100 mm 的氣壓缸，供氣表壓 6 bar，推動 5 kg 的負載伸出，0.6 s 後縮回。排氣端節流。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
supply = model.add("labcontrol.sources.constant", "供氣", {"value": Quantity(7.013, "bar")})
command = model.add(
    "labcontrol.sources.step",
    "命令",
    {"initial_value": 1, "final_value": -1, "step_time": 0.6},
)
way = model.add(
    "labcontrol.pneumatic.directional_valve",
    "方向閥",
    {"conductance": Quantity(1, "dm**3/(s*bar)"), "exhaust": 0.2},
)
cylinder = model.add(
    "labcontrol.pneumatic.cylinder",
    "氣壓缸",
    {"bore": Quantity(32, "mm"), "rod": Quantity(12, "mm"), "stroke": Quantity(100, "mm")},
)
load = model.add(
    "labcontrol.mechanical.mass",
    "負載",
    {"mass": 5, "signs": "+-", "preload": 20, "viscous": 50},
)
stop = model.add(
    "labcontrol.mechanical.stop",
    "擋塊",
    {"lower": 0, "upper": 0.1, "stiffness": 1e6, "damping": 2000},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 4})
model.connect((supply, "y"), (way, "supply"))
model.connect((command, "y"), (way, "command"))
for k in "12":
    model.connect((cylinder, f"p{k}"), (way, f"p{k}"))
    model.connect((way, f"q{k}"), (cylinder, f"q{k}_1"))
model.connect((load, "x"), (cylinder, "x"))
model.connect((load, "v"), (cylinder, "v"))
model.connect((load, "x"), (stop, "a"))
model.connect((load, "v"), (stop, "va"))
model.connect((cylinder, "f"), (load, "f1"))
model.connect((stop, "f"), (load, "f2"))
wanted = ((load, "x"), (cylinder, "p1"), (cylinder, "p2"), (cylinder, "f"))
for i, port in enumerate(wanted, 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.01", solver="radau") as simulation:
    simulation.run("1.2")
record = simulation.result["紀錄"]
position, first, second, force = (series.values for series in record.series)
print("時刻　位置 mm　氣室 1 bar　氣室 2 bar　力 N")
for t in (0, 0.1, 0.2, 0.3, 0.59, 0.7, 0.9, 1.2):
    k = abs(record.time - t).argmin()
    row = (1000 * position[k], first[k] / 1e5, second[k] / 1e5, force[k])
    print(f"{t:.2f}　" + "　".join(f"{value:.1f}" for value in row))
```

輸出：

```text
時刻　位置 mm　氣室 1 bar　氣室 2 bar　力 N
0.00　0.0　1.0　1.0　0.0
0.10　96.2　6.4　2.6　322.6
0.20　100.5　7.0　1.0　482.5
0.30　100.5　7.0　1.0　482.5
0.59　100.5　7.0　1.0　482.5
0.70　99.4　5.6　7.0　-44.7
0.90　49.0　5.7　7.0　-37.0
1.20　-0.4　1.0　7.0　-414.7
```

