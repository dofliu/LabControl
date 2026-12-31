# 流體元件

類型代號都以 `labcontrol.fluid.` 開頭，在模組面板的「流體與熱」。目前有水槽、管路、閥與泵，用於水、油等液體；壓縮空氣使用[氣壓元件](pneumatic.md)，溫度與加熱使用[熱元件](thermal.md)。

## 共同規則

- **壓力都是表壓**，也就是和大氣的差，大氣是 0 Pa。壓力表的讀值通常就是表壓；絕對壓力須先減去大氣壓力。兩者的單位相同，檢查模型時無法分辨。
- **水槽**是儲存液體的元件：輸入流進與流出的流量，輸出底部的壓力與水位。
- **管路、閥與泵**接在兩點之間：輸入兩端的壓力 `a`、`b`，輸出由 `a` 流到 `b` 的流量，反向時是負值。`b` 不接時通往大氣。
- **正負號**：每個流量在水槽的參數「正負號」填一個符號，流入填「＋」，流出填「－」。同一個流量接到 `b` 端的水槽用「＋」，接到 `a` 端的水槽用「－」。
- **兩種元件交替連接**。水槽的壓力與水位只由自己的狀態決定，因此接成一圈不會形成代數迴路。直接接不起來的情形見[替代做法](#不能直接連接時)。
- 接到管路、閥與泵的是**壓力**，不是水位；接錯時會指出單位不同。控制器與示波器用水位比較方便。
- 液體不可壓縮，密度與黏度是固定的數值，不隨溫度改變。每個元件各自填寫密度，同一個系統應該相同。
- 流量只由當時的壓力決定，**沒有包含液體的慣性**，因此看不到水錘，以及兩個水槽之間的來回振盪。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

流量可以輸入 `L/min`、`m**3/hour`，壓力可以輸入 `kPa`、`bar`。

## 水槽 `tank`

截面積 `A` 固定、上方開口的直立水槽：`A dh/dt = 流入的流量總和`，底部的壓力 `p = ρ g h`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `area` | 截面積 | 0.01 m² | 必須大於 0；可以輸入 `300 cm**2` |
| `height` | 高度 | 1 m | 由底部到溢流口的高度，必須大於 0 |
| `signs` | 正負號 | `+-` | 每個流量一個 `+` 或 `-`，最多 32 個；流入為 `+`。沒有流量輸入時留空 |
| `initial_level` | 初始水位 | 0 m | 0 以上，不可超過高度 |
| `density` | 液體密度 | 1000 kg/m³ | |
| `gravity` | 重力加速度 | 9.80665 m/s² | |

| 埠 | 內容 |
|---|---|
| 輸入 `q1`、`q2`… | 流量（m³/s），個數由正負號決定，都必須連接 |
| 輸出 `p` | 底部的壓力（Pa，表壓），接管路與閥 |
| 輸出 `h` | 水位（m），0 到高度 |
| 輸出 `overflow` | 溢流的流量（m³/s），方塊圖上標示「溢流」；可以接到另一個水槽 |
| 輸出 `shortage` | 不足的流量（m³/s），方塊圖上標示「不足」 |

- **滿了以後**水位停在高度，多出的流量由 `overflow` 輸出。
- **空了以後**水位停在 0。這時仍要流出的流量實際上不存在，由 `shortage` 指出。它不是 0 時，**下游得到了不存在的水，之後的結果不能採用**：應該讓泵在低水位時停止，或減少用水。以閥接到大氣或另一個水槽時，水位降到 0 流量也變成 0，不會出現不足；固定的用水、[泵](#泵-pump)，以及往低處的管路才會。
- 流入的體積 = 水槽內的變化 + 溢流 − 不足。
- 變步長求解時會停在剛好滿或空的時刻；定步長最多晚一步，超出的部分直接去除，步長愈小相差愈少。
- `overflow` 與 `shortage` 在同一時刻受流量影響，壓力與水位則不會。用溢流直接決定同一個水槽的流量，會形成代數迴路。
- 執行中改變截面積時水位不變，水量會跳變；把高度調到水位以下時，超出的水立刻消失，不計入溢流。這些不是真實的物理過程。
- 截面積隨水位改變的水槽（例如圓錐或橫放的圓筒）沒有包含。

## 管路 `pipe`

充滿液體的圓管，由壓力差計算流量，包含管壁的摩擦（Darcy–Weisbach 公式）。

- 壓力損失 `Δp = p_a − p_b − ρ g H`，`H` 是 `b` 比 `a` 高多少。
- `Δp = f (L / D) (ρ v² / 2)`，雷諾數 `Re = ρ v D / μ`。
- **層流**（Re 2000 以下）：`f = 64 / Re`，流量和壓差成正比。
- **紊流**（Re 4000 以上）：Colebrook 公式 `1/√f = −2 log₁₀(ε / 3.7D + 2.51 / (Re √f))`。
- 2000 到 4000 之間實際的流動不穩定，沒有確定的數值，這裡以連續的曲線相接，只能當作估計。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `length` | 長度 | 1 m | 必須大於 0；彎頭、接頭與出入口的損失以等效長度加在這裡 |
| `diameter` | 內徑 | 0.01 m | 必須大於 0；可以輸入 `13 mm`。流量對內徑非常敏感，請用實際的內徑，不是標稱的尺寸 |
| `roughness` | 粗糙度 | 1.5e-6 m | 管壁的絕對粗糙度，0 是光滑管；不可超過內徑的 5% |
| `rise` | b 比 a 高 | 0 m | 兩端的高度差，`b` 較低時填負值 |
| `density` | 液體密度 | 1000 kg/m³ | |
| `viscosity` | 動力黏度 | 0.001 Pa·s | 預設約是 20 °C 的水；可以輸入 `3.3 mPa*s` |
| `gravity` | 重力加速度 | 9.80665 m/s² | 沒有高度差時沒有影響 |
| `reynolds` | 輸出雷諾數 | 否 | 開啟後多一個輸出 `re` |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 兩端的壓力（Pa，表壓）；`b` 可以不接，視為通往大氣 |
| 輸出 `q` | 由 `a` 到 `b` 的流量（m³/s） |
| 輸出 `re` | 雷諾數，不分方向；選用 |

- **等效長度**：管件的資料若是損失係數 `K`，等效長度約為 `K D / f`。很短的管路，出入口的損失可能比管壁的摩擦大，不可省略。
- **高度差**：兩個水槽的底部高度不同時填入。平衡時兩邊的水面同高，不是水位相同。
- **由上方注水**：出口在水面以上時通往大氣，`b` 不接，只把流量接到下方的水槽。
- **往低處流的管路**：`rise` 是負值時，水槽空了以後仍會算出流量，水槽以「不足的流量」指出。實際上會吸入空氣。
- 管路須一直充滿液體。有自由水面的排水管與明渠不能使用。

## 閥與孔口 `valve`

流量和壓差的平方根成正比：`q = 開度 × C √Δp`。用於閥、水槽的出口、節流孔與噴嘴。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizing` | 大小的表示方式 | `area` | `area`：`C = 流量係數 × 開口面積 × √(2 / ρ)`；`kv`：由資料手冊的 Kv 換算 |
| `area` | 開口面積 | 0.0001 m² | 全開時的面積，必須大於 0；可以輸入 `70 mm**2` |
| `discharge` | 流量係數 | 0.6 | 必須大於 0；銳緣的孔口約 0.6，圓滑的噴嘴接近 1 |
| `kv` | Kv 值 | 1 | 全開、壓差 1 bar 時，每小時流過幾立方公尺的水 |
| `density` | 液體密度 | 1000 kg/m³ | |
| `transition` | 轉換壓差 | 10 Pa | 0 以上，見下方 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 兩端的壓力（Pa，表壓）；`b` 可以不接，視為通往大氣 |
| 輸入 `opening` | 開度，0 是全關、1 是全開，超出時停在界線；不接時全開。方塊圖上標示「開度」 |
| 輸出 `q` | 由 `a` 到 `b` 的流量（m³/s） |

- 美制的 `Cv` 換成 `Kv`：`Kv = Cv / 1.156`。
- 由量測得到 `q = k √h`（`h` 是水位差）時，流量係數填 1，開口面積填 `k / √(2g)`。
- **轉換壓差** `Δp₀`：平方根在壓差是 0 時斜率無限大，不能線性化，求解器也要用很小的步長。因此使用 `Δp / (Δp² + Δp₀²)^¼`，壓差很小時和壓差成正比。壓差是 `Δp₀` 的 10 倍時，流量只比平方根少 0.25%，100 倍時少 0.0025%。預設的 10 Pa 約是 1 mm 的水位。填 0 就是理想的平方根。
- **水位接近 0 時**流量也變小，因此水槽最後的 1 mm 流得比理想的公式慢。實際上這時表面張力與出口的形狀影響更大，兩者都不準確。
- 流量和開度成正比（線性特性）。等百分比的閥，先以[數學函數](math.md)換算開度；全關時仍有的洩漏沒有包含。
- 沒有包含閥的動作時間、氣蝕與逆止。動作時間可以在開度前面加上轉移函數。

## 泵 `pump`

離心泵：流量愈大，能產生的揚程愈小。資料手冊的最大揚程與最大流量決定曲線，工作點由兩端的壓力決定。

令 `s` 是轉速和額定轉速的比，`x` 是流量和最大流量 `Q₀` 的比，`H₀` 是最大揚程：

`H₀ [s² − α s x − (1 − α) x²] = (p_b − p_a) / ρg + H + H_f x²`，其中 `α = 3 − 4 ×「一半流量時的揚程比例」`

左邊是泵的曲線，右邊是系統需要的揚程：壓力差、高度差 `H` 與管路的損失。轉速改變時依相似定律縮放：流量和轉速成正比，揚程和轉速的平方成正比。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `drive` | 驅動的方式 | `voltage` | `voltage` 電壓、`speed` 轉速、`ratio` 和額定轉速的比例，決定輸入 `drive` 的內容 |
| `rated_voltage` | 額定電壓 | 12 V | 性能曲線的電壓，必須大於 0；以電壓驅動時使用 |
| `rated_speed` | 額定轉速 | 300 rad/s | 性能曲線的轉速，必須大於 0；可以輸入 `2900 rpm`。以轉速驅動，或輸出軸的力矩時使用 |
| `max_head` | 最大揚程 | 3 m | 額定轉速、流量是 0 時的揚程，必須大於 0 |
| `max_flow` | 最大流量 | 0.0001 m³/s | 額定轉速、兩端沒有壓力差時的流量，必須大於 0；可以輸入 `4 L/min` |
| `half_head` | 一半流量時的揚程比例 | 0.75 | 0.55 到 0.75，見下方 |
| `line_loss` | 管路的損失 | 0 m | 和泵串聯的管路在最大流量時損失的揚程，0 以上 |
| `rise` | b 比 a 高 | 0 m | 兩端的高度差，`b` 較低時填負值 |
| `check_valve` | 逆止閥 | 否 | 開啟後流量不會反向 |
| `density` | 液體密度 | 1000 kg/m³ | |
| `gravity` | 重力加速度 | 9.80665 m/s² | |
| `transition` | 轉換壓差 | 10 Pa | 0 以上，用途和[閥](#閥與孔口-valve)相同；0 是理想的曲線 |
| `torque` | 輸出軸的力矩 | 否 | 開啟後多一個輸出 `t`，用於[由馬達帶動](#由馬達帶動) |
| `shutoff_power` | 流量是 0 時的軸功率 | 2 W | `P₀`，額定轉速、出口關閉時，必須大於 0；輸出軸的力矩時使用 |
| `full_power` | 最大流量時的軸功率 | 4 W | `P₁`，額定轉速、最大流量時，必須大於 0；輸出軸的力矩時使用 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b` | 吸入端與出口的壓力（Pa，表壓）；`b` 可以不接，視為通往大氣 |
| 輸入 `drive` | 電壓（V）、轉速（rad/s）或比例，必須連接；小於 0 時視為停止。方塊圖上標示內容 |
| 輸出 `q` | 由 `a` 到 `b` 的流量（m³/s） |
| 輸出 `t` | 轉動泵所需的力矩（N·m），標示 `T`，選用；接到馬達的負載力矩 |

- **曲線的形狀**：由資料手冊的曲線，讀取流量是最大流量一半時的揚程，再除以最大揚程。0.75 是拋物線，0.55 接近直線。手冊只有最大揚程與最大流量時無法得知，保留預設值並試算 0.55，看結果相差多少。比例大於 0.75 的曲線（較平坦，或中間凸起）不能使用。
- 手冊以壓力表示時，`最大揚程 = 壓力 / ρg`，水每 10 kPa 約 1.02 m。
- **管路**：泵與管路都沒有儲存液體，不能直接串聯，因此把管路的損失填在這裡。先由[管路](#管路-pipe)或 Darcy–Weisbach 公式求最大流量時的損失，例如 5 kPa 的水是 0.51 m。損失假設和流量的平方成正比，層流時不準確。
- **停止時**：沒有逆止閥的離心泵擋不住水，出口的壓力較高時會經泵流回來，低轉速推不到需要的高度時也一樣。反向的阻力假設和正向相同，只能當作估計；實際的數值須由量測取得。
- **出口在水面以上**時管路中的水柱仍要計入：`rise` 填出口的高度，`b` 不接，只把流量接到上方的水槽。這時沒有水可以流回，請開啟逆止閥，否則停止後會算出不存在的逆流。
- **轉速與電壓成正比**是近似：沒有包含起動電壓，以及負載使轉速下降。手冊的曲線若是在固定電壓下量得，額定電壓時已經包含後者。升速需要時間時，在輸入前面加上[轉移函數](continuous.md)。
- 可以超過額定的電壓或轉速，數值依相似定律外插；是否允許須查手冊。
- **不檢查吸入端**：吸入的水槽空了以後仍會算出流量，水槽以「不足的流量」指出。沒有包含氣蝕與吸入高度的限制。
- 以電壓驅動時，馬達與泵視為一體，沒有計算電流。需要電流，或轉速隨負載改變時，改為[由馬達帶動](#由馬達帶動)。
- 隔膜泵、齒輪泵與蠕動泵的流量幾乎不受壓力影響，不適用這條曲線：以[增益](math.md)把轉速換成流量，直接接到兩個水槽。

### 由馬達帶動

把「驅動的方式」改為轉速並開啟「輸出軸的力矩」。馬達的角速度 `w` 接到泵的 `drive`，泵的 `t` 接回馬達的負載力矩（正負號「－」），例子見[馬達帶動泵](#馬達帶動泵)。

`軸的力矩 = s² [P₀ + (P₁ − P₀) x / s] / 額定轉速`，也就是額定轉速時軸功率和流量成直線，轉速改變時和轉速的三次方成正比（相似定律）。

- **軸功率**是馬達交給泵的機械功率，不是馬達的輸入功率。手冊只有效率時，`軸功率 = ρ g × 流量 × 揚程 / 效率`；只有輸入電功率時，乘上馬達的效率。
- 實際的曲線不是直線時，選擇在常用的流量範圍內最接近的直線，再讀取它在兩端的數值。
- **軸功率太小**會被拒絕：任何流量下，水得到的功率都不可超過軸功率，也就是效率不可超過 100%。最大揚程、最大流量改變時，軸功率也要一起修改。
- **轉子的慣量**：葉輪與其中的水加到馬達的「轉子慣量」。軸封與軸承的摩擦若不包含在軸功率中，加到馬達的摩擦。
- **超出曲線的範圍**：逆流時使用流量是 0 的力矩，流量超過最大流量時使用最大流量的力矩，反轉時以流量是 0 的力矩阻擋轉動，這三種都只是估計。沒有包含逆流的水推動葉輪，因此停止的泵不會被水帶動。
- 以電壓或比例驅動時也可以輸出力矩，仍須填入額定轉速。

## 不能直接連接時

| 原來的管線 | 做法 |
|---|---|
| 兩段管路串聯，內徑相同 | 合併成一段，長度相加 |
| 兩個閥串聯 | 合併成一個：`1 / Kv² = 1 / Kv₁² + 1 / Kv₂²`；面積乘以流量係數時也相同 |
| 管路與閥串聯 | 其中一個的損失明顯較大時，只用該元件；否則把全開的閥換成等效長度。需要調整開度時，在中間加上實際存在的小水槽或立管（這會改變系統，須用很小的步長或 `radau`，並確認截面積對結果的影響） |
| 泵與管路串聯 | 把管路的損失與高度差填在[泵](#泵-pump)的參數；中間有閥時，把閥全開或固定開度的損失也加進去 |
| 兩條管路並聯 | 兩個元件都接在相同的兩個水槽，流量分別接上 |
| 三條管路接在同一點，而且該點沒有水槽 | 和上面相同，在該點加上小水槽 |
| 固定壓力的水源，例如自來水 | 用[常數](sources.md)表示壓力，接到管路或閥的 `a` |

## 例子

上方水槽（截面積 200 cm²、高 0.5 m，一開始有 0.4 m 的水）以每分鐘 6 L 注水，經內徑 10 mm、長 2 m 的管路流到低 1 m 的下方水槽，再由 Kv 0.9 的閥流到大氣。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
feed = model.add("labcontrol.sources.constant", "注水", {"value": Quantity(6, "L/min")})
upper = model.add(
    "labcontrol.fluid.tank",
    "上方水槽",
    {"area": Quantity(200, "cm**2"), "height": 0.5, "initial_level": 0.4},
)
pipe = model.add(
    "labcontrol.fluid.pipe",
    "管路",
    {"length": 2, "diameter": Quantity(10, "mm"), "rise": -1, "reynolds": True},
)
lower = model.add(
    "labcontrol.fluid.tank",
    "下方水槽",
    {"area": Quantity(200, "cm**2"), "height": 1.2, "initial_level": 0.6},
)
valve = model.add("labcontrol.fluid.valve", "出口閥", {"sizing": "kv", "kv": 0.9})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 7})
model.connect((feed, "y"), (upper, "q1"))
model.connect((upper, "p"), (pipe, "a"))
model.connect((lower, "p"), (pipe, "b"))
model.connect((pipe, "q"), (upper, "q2"))
model.connect((pipe, "q"), (lower, "q1"))
model.connect((lower, "p"), (valve, "a"))
model.connect((valve, "q"), (lower, "q2"))
wanted = {
    "上方水位": (upper, "h"),
    "下方水位": (lower, "h"),
    "管路流量": (pipe, "q"),
    "雷諾數": (pipe, "re"),
    "出口流量": (valve, "q"),
    "上方溢流": (upper, "overflow"),
    "上方不足": (upper, "shortage"),
}
for i, port in enumerate(wanted.values(), 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.1") as simulation:
    simulation.run("3000")
for text, series in zip(wanted, simulation.result["紀錄"].series, strict=True):
    low, high, last = series.values.min(), series.values.max(), series.values[-1]
    print(f"{text}：{low:.4g} 到 {high:.4g}，最後 {last:.4g} {series.unit}")
```

輸出：

```text
上方水位：0.3279 到 0.5，最後 0.5 m
下方水位：0.6 到 1.145，最後 1.145 m
管路流量：8.377e-05 到 0.0001332，最後 8.377e-05 m**3/s
雷諾數：1.067e+04 到 1.696e+04，最後 1.067e+04 1
出口流量：6.064e-05 到 8.377e-05，最後 8.377e-05 m**3/s
上方溢流：0 到 1.623e-05，最後 1.623e-05 m**3/s
上方不足：0 到 0，最後 0 m**3/s
```

- 管路每分鐘只能流過 5.0 L，因此上方水槽滿了，多出的 1.0 L 溢流。換成較粗的管路才能全部流下去。
- 用手核對下方的水位：流量是每小時 0.302 m³，出口閥的壓差是 `(0.302 / 0.9)² = 0.112 bar`，相當於 1.15 m。
- 雷諾數一直大於 4000，是紊流。
- 不足的流量一直是 0，因此結果可以採用。若兩個水槽都由空的開始，往低處的管路會由空的上方水槽抽水，不足的流量就不是 0。

### 泵把水送到高處

12 V 的泵（最大揚程 3 m、最大流量 4 L/min）把水送到高 1 m 的水槽，5 分鐘後斷電。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
volts = model.add(
    "labcontrol.sources.step",
    "電壓",
    {"initial_value": Quantity(12, "V"), "final_value": Quantity(0, "V"), "step_time": 300},
)
lower = model.add(
    "labcontrol.fluid.tank",
    "下方水槽",
    {"area": Quantity(600, "cm**2"), "height": 0.5, "signs": "-", "initial_level": 0.4},
)
pump = model.add(
    "labcontrol.fluid.pump",
    "泵",
    {
        "max_head": 3,
        "max_flow": Quantity(4, "L/min"),
        "half_head": 0.65,
        "line_loss": 0.5,
        "rise": 1,
    },
)
upper = model.add(
    "labcontrol.fluid.tank",
    "上方水槽",
    {"area": Quantity(300, "cm**2"), "height": 0.6, "signs": "+"},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((volts, "y"), (pump, "drive"))
model.connect((lower, "p"), (pump, "a"))
model.connect((upper, "p"), (pump, "b"))
model.connect((pump, "q"), (lower, "q1"))
model.connect((pump, "q"), (upper, "q1"))
model.connect((pump, "q"), (scope, "u1"))
model.connect((lower, "h"), (scope, "u2"))
model.connect((upper, "h"), (scope, "u3"))

with Simulation(compile_model(model), step="0.1") as simulation:
    simulation.run("600")
flow, low, high = simulation.result["紀錄"].series
print("時刻　流量 L/min　下方水位 m　上方水位 m")
for second in (0, 100, 299, 301, 400, 600):
    k = 10 * second
    q = flow.values[k] * 60000
    print(f"{second:3} s　{q:.3f}　{low.values[k]:.4f}　{high.values[k]:.4f}")
```

輸出：

```text
時刻　流量 L/min　下方水位 m　上方水位 m
  0 s　3.174　0.4000　0.0000
100 s　2.957　0.3149　0.1703
299 s　2.540　0.1630　0.4740
301 s　-3.019　0.1631　0.4737
400 s　-2.733　0.2422　0.3155
600 s　-2.153　0.3779　0.0441
```

- 用手核對一開始的流量：需要的揚程是 1 − 0.4 = 0.6 m，`3 − 1.2 x − 1.8 x² = 0.6 + 0.5 x²`，`x` = 0.793，也就是 3.17 L/min。
- 上方的水位升高、下方降低，需要的揚程增加，流量因此減少。
- 斷電後水流回下方，流量是負值。把「逆止閥」開啟，水就留在上方。

### 馬達帶動泵

直流馬達以 12 V 帶動泵，把水送到高 1 m 的水槽。泵的額定轉速是 300 rad/s，由馬達與泵決定實際的轉速。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
volts = model.add("labcontrol.sources.constant", "電壓", {"value": Quantity(12, "V")})
inlet = model.add("labcontrol.sources.constant", "吸入端", {"value": Quantity(0, "Pa")})
motor = model.add(
    "labcontrol.motors.dc_motor",
    "馬達",
    {"resistance": 1.5, "inductance": 2e-3, "constant": 0.036, "inertia": 2e-5},
)
pump = model.add(
    "labcontrol.fluid.pump",
    "泵",
    {
        "drive": "speed",
        "rated_speed": 300,
        "max_head": 3,
        "max_flow": Quantity(6, "L/min"),
        "rise": 1,
        "check_valve": True,
        "torque": True,
        "shutoff_power": 2,
        "full_power": 4,
    },
)
tank = model.add(
    "labcontrol.fluid.tank", "水槽", {"area": Quantity(50, "cm**2"), "height": 2, "signs": "+"}
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 5})
model.connect((volts, "y"), (motor, "v"))
model.connect((motor, "w"), (pump, "drive"))
model.connect((pump, "t"), (motor, "t1"))
model.connect((inlet, "y"), (pump, "a"))
model.connect((tank, "p"), (pump, "b"))
model.connect((pump, "q"), (tank, "q1"))
wanted = ((motor, "w"), (motor, "i"), (pump, "t"), (pump, "q"), (tank, "h"))
for i, port in enumerate(wanted, 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.1", solver="radau") as simulation:
    simulation.run("300")
record = simulation.result["紀錄"]
print("時刻　轉速 rad/s　電流 A　力矩 mN·m　流量 L/min　水位 m")
for second in (1, 60, 120, 300):
    k = int(abs(record.time - second).argmin())
    w, i, t, q, h = (s.values[k] for s in record.series)
    print(f"{second:3} s　{w:.1f}　{i:.3f}　{1000 * t:.2f}　{q * 60000:.2f}　{h:.3f}")
```

輸出：

```text
時刻　轉速 rad/s　電流 A　力矩 mN·m　流量 L/min　水位 m
  1 s　317.5　0.381　13.70　5.30　0.017
 60 s　318.9　0.346　12.45　4.16　0.948
120 s　320.4　0.311　11.18　3.01　1.665
300 s　321.3　0.289　10.39　2.30　2.000
```

- 用手核對一開始的轉速（水位接近 0，需要的揚程是 1 m）：轉速比 `s` = 317.5 / 300 = 1.058，流量比 `x = √(s² − 1/3)` = 0.887，也就是 5.32 L/min。泵需要的力矩是 `s² (2 + 2 × 0.887 / 1.058) / 300` = 13.7 mN·m，馬達的力矩 `0.036 × (12 − 0.036 × 317.5) / 1.5` 也是 13.7 mN·m。
- 水位升高時流量減少，泵需要的力矩變小，電流減少，轉速略為增加。離心泵的出口關小時電流下降，就是這個原因。
- 300 s 時水槽已經滿了（2 m），多出的水由溢流口流走。
- 馬達的電氣時間常數只有 1.3 ms，注水卻要幾分鐘，因此使用 `radau`；改用 `rk4` 時步長須小於約 1 ms。
