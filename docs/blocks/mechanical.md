# 機械元件

類型代號都以 `labcontrol.mechanical.` 開頭。目前有質量與慣量；彈簧、阻尼、摩擦與傳動還沒有完成，可以先用[增益](math.md#增益-gain)與[加減](math.md#加減-sum)組成。

## 共同規則

- **質量與慣量是儲存運動的元件**：輸入力或力矩，輸出速度與位置，不需要另外接積分。
- **正負號**：正方向由使用者決定，同一個軸上的力、速度與位置都使用相同的正方向。每個輸入在參數「正負號」填一個符號，負號表示該力和正方向相反，例如彈簧力 `k x`、阻尼力 `c v` 與負載力矩。
- **兩個元件互相作用時**，同一個力接到一邊用「＋」、另一邊用「－」，合起來的動量才會守恆。
- **兩個慣量不能直接相接**：中間要有彈性軸；剛性連接時，把慣量相加成一個，或使用折算慣量。
- **速度與位置只由狀態決定**，因此經過彈簧或阻尼接回來不會形成代數迴路。
- **求解器**：定步長的步長應明顯小於系統最快的振動週期。接上很硬的彈簧時須縮小步長，或改用變步長。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它們是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

## 質量 `mass`

沿著一條直線移動的物體。

`(m + 折算質量) × 加速度 = 各個力的總和 − m g sin(仰角)`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `mass` | 質量 | 1 kg | 必須大於 0 |
| `signs` | 正負號 | `+` | 每個力一個 `+` 或 `-`，最多 32 個；沒有力的輸入時留空，例如自由落下 |
| `incline` | 仰角 | 0 | 正方向和水平面的夾角，-90° 到 90°：水平是 `0`，正方向朝上是 `90 deg`，朝下是 `-90 deg` |
| `gravity` | 重力加速度 | 9.80665 m/s² | 標準值，各地略有不同；仰角是 0 時沒有影響 |
| `initial_position` | 初始位置 | 0 m | |
| `initial_speed` | 初始速度 | 0 m/s | |
| `acceleration` | 輸出加速度 | 否 | 開啟後多一個輸出 `acceleration` |

| 埠 | 內容 |
|---|---|
| 輸入 `f1`、`f2`… | 力（N），個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算質量（kg），方塊圖上標示 `m`；可以不接，視為 0 |
| 輸出 `v`、`x` | 速度（m/s）、位置（m） |
| 輸出 `acceleration` | 加速度（m/s²），選用 |

折算質量來自一起運動的轉動零件，例如滾筒的 `J / r²`，因此增加慣性但**不增加重量**。一起移動的物體請直接加到質量。

## 慣量 `inertia`

繞固定軸轉動的物體，例如馬達的轉子與飛輪。

`(J + 折算慣量) × 角加速度 = 各個力矩的總和`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `inertia` | 轉動慣量 | 1 kg·m² | 必須大於 0；可以輸入 `300 g*cm**2` |
| `signs` | 正負號 | `+` | 每個力矩一個 `+` 或 `-`，最多 32 個；沒有力矩的輸入時留空 |
| `initial_angle` | 初始角度 | 0 rad | 可以輸入 `45 deg` |
| `initial_speed` | 初始角速度 | 0 rad/s | 可以輸入 `60 rpm` |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |

| 埠 | 內容 |
|---|---|
| 輸入 `t1`、`t2`… | 力矩（N·m），個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），方塊圖上標示 `J`；可以不接，視為 0 |
| 輸出 `w`、`angle` | 角速度（rad/s）、角度（rad）；角度會一直累加，不會在一圈後歸零 |
| 輸出 `acceleration` | 角加速度（rad/s²），選用 |

負載經過減速比 `n`（馬達轉速 ÷ 負載轉速）的齒輪連接時，折算到馬達側的慣量是 `負載慣量 / n²`。重心不在軸上而受重力影響的物體（單擺）不能只用慣量表示，須另外加上重力的力矩。

## 使用時注意

- **折算質量與折算慣量必須固定不變。** 隨時間或角度改變時，運動方程式會多出一項，這裡沒有計算，結果會不正確，也不會出現警告。小於 0 時停止模擬並說明。
- **加速度輸出**在同一時刻受輸入影響。用來顯示或記錄沒有問題，但經過計算再接回力或力矩的輸入時會形成代數迴路；速度與位置不受影響。
- 沒有摩擦與行程限制，物體不會自己停下來。
- 執行中可以調整質量、轉動慣量、正負號、仰角與重力加速度，速度與位置保持連續。改變質量時動量與動能會跟著改變，這相當於換一個物體，不是真實的物理過程。正負號的個數不能在執行中改變。

## 例子

2 kg 的物體由靜止以 30 N 垂直往上推。加速度是 `30 / 2 − 9.80665 = 5.19335 m/s²`。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
push = model.add("labcontrol.sources.constant", "推力", {"value": Quantity(30, "N")})
body = model.add(
    "labcontrol.mechanical.mass",
    "物體",
    {"mass": 2, "incline": Quantity(90, "deg"), "acceleration": True},
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((push, "y"), (body, "f1"))
for i, port in enumerate(("acceleration", "v", "x"), 1):
    model.connect((body, port), (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.01") as simulation:
    simulation.run("2")
record = simulation.result["紀錄"]
for k in (0, 100, 200):
    a, v, x = (series.values[k] for series in record.series)
    print(f"{record.time[k]:.0f} s：{a:.5f} m/s²，{v:.5f} m/s，{x:.5f} m")
```

輸出：

```text
0 s：5.19335 m/s²，0.00000 m/s，0.00000 m
1 s：5.19335 m/s²，5.19335 m/s，2.59668 m
2 s：5.19335 m/s²，10.38670 m/s，10.38670 m
```
