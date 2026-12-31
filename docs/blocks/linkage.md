# 連桿機構

類型代號以 `labcontrol.mechanical.` 開頭，和[機械元件](mechanical.md)同一類。目前有滑塊曲柄，可以表示往復式的泵與壓縮機、沖床、往復滑台，以及由滑塊的力推動曲柄的引擎。

## 共同規則

- **剛體的機構，沒有自己的狀態**：滑塊的速度與位置直接由曲柄的角度決定，沒有間隙與彈性。
- **接在一個[慣量](mechanical.md#慣量-inertia)上**，接法和[傳動元件](transmission.md#共同規則)相同：慣量的角速度與角度接到 `w1` 與 `angle1`，`t1` 接回慣量，正負號用「**－**」。兩個方向都接上不會形成代數迴路。
- **由慣量的初始角度決定從哪裡開始**，機構本身沒有初始位置。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)。
- 預設值不是特定產品的規格，也**沒有和實體比對**。

## 滑塊曲柄 `slider_crank`

曲柄的角度 `θ` 是 0 時指向滑塊，也就是沒有偏置時離軸心最遠的死點。滑塊的正方向是遠離軸心。

`x = r cos θ + √(l² − (r sin θ − e)²)`，`k = dx/dθ`，`滑塊速度 = k × 曲柄角速度`

`t1 = k × 負載力 + m k (dk/dθ) ω²`，`added = m k²`，`friction = 摩擦力 × |k|`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `crank` | 曲柄半徑 | 0.03 m | `r`，軸心到曲柄銷的距離；沒有偏置時行程是 `2r` |
| `rod` | 連桿長度 | 0.1 m | `l`，兩個銷的距離；必須大於 `r + |e|`，否則曲柄轉不過去，會拒絕 |
| `offset` | 偏置 | 0 m | `e`，滑塊的路徑偏離軸心的距離，曲柄轉到 90° 的那一側為正 |
| `zero` | 位置的零點 | `axis` | `axis` 曲柄的軸心、`near` 離軸心最近的死點（位置在 0 與行程之間） |
| `load` | 滑塊的質量 | 0 kg | `m`，和滑塊一起移動的物體 |
| `friction` | 滑塊的摩擦力 | 0 N | 和速度無關，方向永遠和運動相反 |

| 埠 | 內容 |
|---|---|
| 輸入 `w1`、`angle1` | 曲柄的角速度（rad/s）與角度（rad），都必須連接 |
| 輸入 `f2` | 負載力（N），以阻擋滑塊往正方向移動為正；可以直接接彈簧與阻尼的輸出，不接時視為 0。推動滑塊往正方向的力填負值 |
| 輸出 `v2`、`x2` | 滑塊的速度（m/s）與位置（m） |
| 輸出 `t1` | 傳回曲柄的力矩（N·m），包含滑塊的慣性力 |
| 輸出 `added` | 折算慣量（kg·m²），標示 `J`；`load` 大於 0 時才有，接到慣量的 `J` |
| 輸出 `friction` | 摩擦力矩（N·m），標示 `Tf`；`friction` 大於 0 時才有，接到慣量的 `Tf` |

慣量的 `Tf` 要先開啟參數[「外加的摩擦力矩的輸入」](mechanical.md#外加的摩擦)。`added` 與 `friction` 出現而沒有接上時，檢查模型會提醒；忽略它會漏掉滑塊的質量或摩擦。

### 死點

曲柄和連桿成一直線時是死點，滑塊的速度是 0，換方向移動。

- 沒有偏置時在 0° 與 180°。有偏置時，最遠的在 `asin(e / (l + r))`，最近的在 `180° + asin(e / (l − r))`，兩個方向所轉的角度不同（急回機構）。
- 行程是 `√((l + r)² − e²) − √((l − r)² − e²)`。
- 在死點時 `k` 是 0：滑塊的力再大也不會推動曲柄，折算慣量與摩擦力矩也是 0。由滑塊推動時，要靠曲柄的慣量（飛輪）轉過死點，或由別的角度開始。

### 使用時注意

- **連桿的質量**沒有自己的參數。常用的近似是依質心的位置分成兩份：靠近滑塊的加到 `load`，靠近曲柄銷的以 `質量 × r²` 加到曲柄的慣量。它的合計質量與質心正確，但對質心的轉動慣量只是近似。
- **重力**沒有自動計算。滑塊垂直移動、正方向朝上時，把 `m g` 當成負載力接上；曲柄不平衡的重量另外以力矩加到慣量。
- **摩擦力是固定的數值**，沒有計入連桿的側向力使滑塊壓向導軌的變化，也沒有銷與軸承的摩擦；後者可以填在慣量的[摩擦](mechanical.md#摩擦)。
- **求解器**：連桿只比 `r + |e|` 長一點時，滑塊在死點附近的加速度變化很急，請使用變步長，或明顯縮小步長再比較結果。
- 執行中可以調整尺寸、質量與摩擦力，但 `load` 與 `friction` 不能在 0 與大於 0 之間切換，因為輸出的埠會改變。改變尺寸時滑塊的位置會跳變，這不是真實的物理過程。
- **線性化**的結果只適用於選擇的角度附近，因為 `k` 隨角度改變。
- 連桿比曲柄短、只能來回擺動的機構，以及四連桿機構沒有包含。

## 例子

曲柄半徑 20 mm、連桿 80 mm，滑塊 0.5 kg，摩擦力 10 N。每圈走 4 個半徑的路程，因此摩擦損失 `4 × 0.02 × 10` = 0.8 J，平均需要 `0.8 / 2π` 約 0.127 N·m。飛輪由 300 rpm 開始，施加這個力矩後，每一圈結束時的轉速不變，但一圈之中隨滑塊加速與減速而變動。輸出取最接近整圈的一筆，因此可能相差 0.1 rpm。

```python
import math

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
torque = model.add(
    "labcontrol.sources.constant", "馬達力矩", {"value": Quantity(0.8 / (2 * math.pi), "N*m")}
)
wheel = model.add(
    "labcontrol.mechanical.inertia",
    "飛輪",
    {"inertia": 0.002, "signs": "+-", "outside": True, "initial_speed": Quantity(300, "rpm")},
)
link = model.add(
    "labcontrol.mechanical.slider_crank",
    "滑塊曲柄",
    {
        "crank": Quantity(20, "mm"),
        "rod": Quantity(80, "mm"),
        "zero": "near",
        "load": 0.5,
        "friction": 10,
    },
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 4})
model.connect((torque, "y"), (wheel, "t1"))
model.connect((wheel, "w"), (link, "w1"))
model.connect((wheel, "angle"), (link, "angle1"))
model.connect((link, "t1"), (wheel, "t2"))
model.connect((link, "added"), (wheel, "added"))
model.connect((link, "friction"), (wheel, "friction"))
for i, port in enumerate(((wheel, "w"), (wheel, "angle"), (link, "x2"), (link, "v2")), 1):
    model.connect(port, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.001", solver="rk45") as simulation:
    simulation.run("1")
w, angle, x, v = (series.values for series in simulation.result["紀錄"].series)
rpm = w * 30 / math.pi
print(f"位置 {1000 * x.min():.1f} 到 {1000 * x.max():.1f} mm，最高速度 {abs(v).max():.3f} m/s")
print(f"轉速 {rpm.min():.1f} 到 {rpm.max():.1f} rpm")
for turn in (1, 2, 3):
    k = abs(angle - 2 * math.pi * turn).argmin()
    print(f"第 {turn} 圈結束：{rpm[k]:.1f} rpm")
```

輸出：

```text
位置 0.0 到 40.0 mm，最高速度 0.619 m/s
轉速 282.1 到 304.6 rpm
第 1 圈結束：300.0 rpm
第 2 圈結束：299.9 rpm
第 3 圈結束：299.9 rpm
```
