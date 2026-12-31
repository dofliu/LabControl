# 單擺，以及滑車與單擺

類型代號都以 `labcontrol.mechanical.` 開頭，和[機械元件](mechanical.md)同一類。[單擺](#單擺-pendulum)的轉軸固定，也可以表示單軸的機械手臂；[滑車與單擺](#滑車與單擺-cart_pendulum)的轉軸裝在水平移動的滑車上，可以表示吊車與倒單擺。

## 共同規則

- **儲存運動的元件**：輸入力或力矩，輸出速度與位置，不需要另外接積分。正負號、連接方式與求解器的建議和[質量與慣量](mechanical.md#共同規則)相同。
- **使用完整的算式**，沒有小角度的近似；可以轉超過一圈，角度持續累加，不會每圈歸零。
- **角度的零點**由參數 `zero` 決定：`down`（垂下）用於單擺與吊車，`up`（直立）用於倒單擺。
- **角度為正時，擺往正方向偏**，兩種零點都相同：`擺錘的水平位置 = 滑車的位置 + 擺長 × sin(擺角)`。因此由垂下起算時，正方向向右就是逆時針；由直立起算時是順時針。
- **擺是剛體**：吊索換成擺桿來計算。吊索只能拉，擺角很大或滑車急加速時可能鬆弛，這裡沒有判斷。
- 質心與轉動慣量由使用者填入。質量集中在一點時 `inertia` 是 0；全長 `L` 的均勻桿子，`length` 是 `L / 2`，`inertia` 是 `質量 × L² / 12`。桿子末端另有重物時，先求出合計的質心與對質心的轉動慣量。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值不是特定產品的規格，也**沒有和實體比對**。

## 單擺 `pendulum`

`(J + 折算慣量) × 角加速度 = 各個力矩的總和 ∓ m g l sin(角度) − 摩擦力矩`

`J = inertia + m l²` 是對轉軸的轉動慣量。`∓` 在垂下時是負，在直立時是正。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `mass` | 擺的質量 | 0.2 kg | 必須大於 0，擺錘與擺桿合計 |
| `length` | 擺長 | 0.3 m | 必須大於 0，轉軸到質心的距離 |
| `inertia` | 對質心的轉動慣量 | 0 kg·m² | 質量集中在一點時是 0 |
| `zero` | 角度的零點 | `down` | `down` 垂下、`up` 直立 |
| `gravity` | 重力加速度 | 9.80665 m/s² | 擺在斜面上擺動時，填 `g × sin(斜面和水平面的夾角)`；水平面上是 0 |
| `signs` | 正負號 | 留空 | 每個力矩一個 `+` 或 `-`；沒有力矩時留空，自由擺動 |
| `initial_angle` | 初始角度 | 0 rad | 可以輸入 `30 deg` |
| `initial_speed` | 初始角速度 | 0 rad/s | |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |
| `viscous` | 黏滯係數 | 0 N·m·s/rad | 和角速度成正比的摩擦 |
| `static` | 靜摩擦力矩 | 0 N·m | 不可小於動摩擦力矩 |
| `kinetic` | 動摩擦力矩 | 0 N·m | 和轉速無關的摩擦 |
| `outside` | 外加的摩擦力矩的輸入 | 否 | 開啟後多一個輸入 `friction`，見[外加的摩擦](mechanical.md#外加的摩擦) |

| 埠 | 內容 |
|---|---|
| 輸入 `t1`、`t2`… | 力矩（N·m），個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），標示 `J`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力矩（N·m），標示 `Tf`，選用；有的時候必須連接 |
| 輸出 `w`、`angle` | 角速度（rad/s）、角度（rad） |
| 輸出 `acceleration` | 角加速度（rad/s²），選用 |

- 小角度的週期是 `2π √(J / (m g l))`，點質量是 `2π √(l / g)`。由 90° 放開時長 18%。
- 摩擦的算法和慣量[相同](mechanical.md#摩擦)：重力的力矩小於靜摩擦力矩時停在原處，速度剛好是 0。
- **馬達經減速機帶動手臂**：以手臂為主，馬達的力矩先乘以減速比接到力矩的輸入，`馬達的轉動慣量 × 減速比²` 接到 `added`。需要計入減速機的效率時，改以馬達的[慣量](mechanical.md#慣量-inertia)與[齒輪](transmission.md#齒輪-gear)為主，手臂經扭轉彈簧與旋轉阻尼接在齒輪的輸出。

## 滑車與單擺 `cart_pendulum`

滑車沿著水平軌道移動，擺的轉軸裝在滑車上，兩者互相影響。令 `J = inertia + m l²`：

`(M + 折算質量 + m) a + m l (α cos θ − ω² sin θ) = 各個力的總和 − 滑車的摩擦力`

`J α + m l a cos θ = 擺的力矩的總和 ∓ m g l sin θ − pivot × ω`

`a` 是滑車的加速度，`θ`、`ω`、`α` 是擺角、角速度與角加速度；`∓` 在垂下時是負，在直立時是正。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `mass` | 滑車的質量 | 0.5 kg | `M`，必須大於 0，不包含擺 |
| `bob` | 擺的質量 | 0.2 kg | `m`，必須大於 0，擺錘與擺桿合計 |
| `length` | 擺長 | 0.3 m | `l`，必須大於 0，轉軸到質心的距離 |
| `inertia` | 對質心的轉動慣量 | 0 kg·m² | 質量集中在一點時是 0 |
| `zero` | 角度的零點 | `down` | `down` 垂下、`up` 直立 |
| `gravity` | 重力加速度 | 9.80665 m/s² | |
| `signs` | 正負號 | `+` | 作用在滑車上的力，每個一個符號 |
| `torques` | 擺的力矩的正負號 | 留空 | 作用在擺上的力矩，每個一個符號；沒有時留空 |
| `initial_position` | 初始位置 | 0 m | |
| `initial_speed` | 初始速度 | 0 m/s | |
| `initial_angle` | 初始擺角 | 0 rad | 可以輸入 `5 deg` |
| `initial_angular_speed` | 初始角速度 | 0 rad/s | |
| `acceleration` | 輸出加速度 | 否 | 開啟後多兩個輸出 |
| `viscous` | 黏滯係數 | 0 N·s/m | 滑車的摩擦，和速度成正比 |
| `static` | 靜摩擦力 | 0 N | 滑車開始移動所需的力，不可小於動摩擦力 |
| `kinetic` | 動摩擦力 | 0 N | 滑車移動時和速度無關的摩擦 |
| `pivot` | 轉軸的黏滯係數 | 0 N·m·s/rad | 擺的摩擦，和角速度成正比 |
| `outside` | 外加的摩擦力的輸入 | 否 | 開啟後多一個輸入 `friction`，例如滑車的煞車 |

| 埠 | 內容 |
|---|---|
| 輸入 `f1`、`f2`… | 作用在滑車上的力（N），都必須連接 |
| 輸入 `t1`、`t2`… | 作用在擺上的力矩（N·m），標示 `T`，由 `torques` 決定，都必須連接 |
| 輸入 `added` | 折算質量（kg），標示 `m`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力（N），標示 `Ff`，選用；有的時候必須連接 |
| 輸出 `v`、`x` | 滑車的速度（m/s）、位置（m） |
| 輸出 `w`、`angle` | 擺的角速度（rad/s）、擺角（rad） |
| 輸出 `acceleration`、`angular_acceleration` | 滑車的加速度（m/s²）、擺的角加速度（rad/s²），選用 |

- 滑車由馬達經皮帶帶動時，馬達的 `轉動慣量 / 輪子半徑²` 接到 `added`，`力矩 / 輪子半徑` 接到力。
- 滑車停住時速度剛好是 0，擺仍然繼續擺動；擺的反作用力超過靜摩擦力時，滑車才開始移動。
- **摩擦力是固定的數值**，沒有計入擺動時軌道正向力的變化。知道摩擦係數時，以 `摩擦係數 × (M + m) g` 估計。
- 擺的轉軸只有黏滯摩擦，沒有乾摩擦。
- 滑車沒有行程限制，需要時以 `x` 與 `v` 接上[行程擋塊](mechanical.md#行程擋塊-stop)，力接回來用「－」。擺會直接穿過軌道；軌道擋住擺時，以[角度擋塊](mechanical.md#角度擋塊-angle_stop)接到擺的力矩。
- 設計直立的控制器時，`zero` 選 `up`，在擺角 0 的位置[線性化](../USER_GUIDE.md#模型的線性化)，靜摩擦與動摩擦填 0；停住的滑車不受推力影響，線性化的結果不能用來設計控制器。
- 範例[倒單擺](../../examples/README.md#倒單擺-inverted_pendulumlcmodel)以基本模組組成同一組方程式，換成這個模組後閉迴路的結果相同。

## 使用時注意

- 執行中可以調整質量、擺長、轉動慣量、重力加速度、摩擦、零點與正負號，位置、角度與速度保持連續。改變質量或擺長時能量會跳變，這不是真實的物理過程；吊索在吊運中逐漸收放的情形不能這樣表示。執行中切換零點會使擺跳到另一側，請不要使用。
- 折算質量與折算慣量必須[固定不變](mechanical.md#使用時注意)。
- 倒立與轉過最高點的運動對微小的差異很敏感，長時間的軌跡會因求解器與步長而不同；需要時以能量是否守恆檢查步長。

## 例子

擺長 0.3 m 的單擺由 90° 放開。小角度的週期是 1.099 s，大角度的精確值是 1.297 s。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
swing = model.add(
    "labcontrol.mechanical.pendulum",
    "單擺",
    {"length": 0.3, "initial_angle": Quantity(90, "deg")},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 1})
model.connect((swing, "angle"), (scope, "u1"))

with Simulation(compile_model(model), step="0.001") as simulation:
    simulation.run("2")
record = simulation.result["紀錄"]
angle = record.series[0].values
# 第一次與第二次由正變負，相隔一個週期
down = [k for k in range(len(angle) - 1) if angle[k] > 0 >= angle[k + 1]]
print(f"週期 {record.time[down[1]] - record.time[down[0]]:.3f} s")
```

輸出：

```text
週期 1.297 s
```

吊車：10 kg 的滑車以 1 m 的吊索吊著 5 kg 的重物，以 15 N 推 1 秒後不再出力。合計的動量是 `15 N × 1 s`，因此重物擺動時，平均速度仍是 `15 / (10 + 5)` = 1 m/s。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
push = model.add(
    "labcontrol.sources.step",
    "推力",
    {"initial_value": Quantity(15, "N"), "final_value": 0, "step_time": 1},
)
crane = model.add(
    "labcontrol.mechanical.cart_pendulum", "吊車", {"mass": 10, "bob": 5, "length": 1}
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((push, "y"), (crane, "f1"))
for i, port in enumerate(("v", "x", "angle"), 1):
    model.connect((crane, port), (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.01") as simulation:
    simulation.run("3")
record = simulation.result["紀錄"]
for k in (0, 100, 200, 300):
    v, x, angle = (series.values[k] for series in record.series)
    print(f"{record.time[k]:.0f} s：{v:.3f} m/s，{x:.3f} m，擺角 {angle * 180 / 3.14159265:.2f}°")
```

輸出：

```text
0 s：0.000 m/s，0.000 m，擺角 0.00°
1 s：0.920 m/s，0.560 m，擺角 -10.34°
2 s：1.205 m/s，1.466 m，擺角 5.84°
3 s：0.757 m/s，2.493 m，擺角 1.20°
```
