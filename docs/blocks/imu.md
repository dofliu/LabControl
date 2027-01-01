# IMU（加速度計與陀螺儀）

類型代號以 `labcontrol.sensors.` 開頭，在模組面板的「感測與致動」。用來檢查由 IMU 估計角度的控制器，例如倒單擺與平衡車。

預設值不是特定產品的規格，也**沒有和實體比對**。

## 平面 IMU `imu`

裝在平面運動物體上的兩軸加速度計與一軸陀螺儀。輸入物體的運動，輸出理想的讀值；誤差、雜訊與取樣另外[加上](#加上誤差與取樣)。

**座標**：固定座標的 x 軸水平向右、y 軸向上，逆時針為正。IMU 的 x、y 軸跟著物體轉動；z 軸垂直於運動的平面，朝向看圖的人。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `x` | 安裝位置 x | 0 m | 角度是 0 時，IMU 在參考點右方多遠 |
| `y` | 安裝位置 y | 0 m | 角度是 0 時，IMU 在參考點上方多遠；垂下的擺填負值 |
| `mounting` | 安裝角度 | 0 rad | 角度是 0 時，IMU 的 x 軸由水平向右逆時針轉了多少；也可以表示沒有裝正的誤差，例如 `2 deg` |
| `direction` | 輸入角度的方向 | `ccw` | `ccw` 逆時針為正、`cw` 順時針為正 |
| `gravity` | 重力加速度 | 9.80665 m/s² | 在水平面上運動（轉盤、從上方看的車子）時填 0 |

| 埠 | 內容 |
|---|---|
| 輸入 `angle`、`w` | 物體的角度（rad）與角速度（rad/s），都必須連接 |
| 輸入 `angular_acceleration` | 角加速度（rad/s²）；安裝位置不在參考點時必須連接 |
| 輸入 `ax`、`ay` | 參考點的水平與垂直加速度（m/s²）；不接時視為固定不動 |
| 輸出 `fx`、`fy` | 加速度計 x、y 軸的讀值（m/s²） |
| 輸出 `gyro` | 陀螺儀 z 軸的讀值（rad/s），一律逆時針為正 |

參考點是 `ax`、`ay` 所在的點，通常是轉軸。以下的角度與 `ω`、`α` 都以逆時針為正，`r = (x, y)`：

- `安裝點的加速度 = 參考點的加速度 + 旋轉(角度) × (−α y − ω² x, α x − ω² y)`
- `加速度計的讀值 = 安裝點的加速度 − 重力`，再換到 IMU 的座標軸
- `陀螺儀的讀值 = ω`，和安裝位置無關

### 加速度計的讀值

- **靜止時不是 0**，而是向上 1 g，因為桌面向上支撐它；自由落下時才是 0。
- **旋轉時有向心加速度** `ω² r`，朝向轉軸。例如 300 rpm、半徑 5 cm 是 49.3 m/s²，約 5 g。
- 角速度改變時有切線加速度 `α r`。裝在轉軸上時兩者都是 0，因此較適合量傾角。
- 資料手冊常以 g 表示：單位寫 `g_0`（例如 `2 g_0`、`30 mg_0`），`g` 是公克。

### 和機械元件相接

| 元件 | 接法 | 參數 |
|---|---|---|
| [單擺](pendulum.md#單擺-pendulum)，由垂下起算 | `angle`、`w`、`acceleration` 接到角度、角速度、角加速度 | `direction` 是 `ccw`；裝在桿子上離轉軸 `d` 處時 `y = −d` |
| 單擺，由直立起算 | 同上 | `direction` 是 `cw`，`y = d` |
| [滑車與單擺](pendulum.md#滑車與單擺-cart_pendulum) | 另外把 `acceleration` 接到 `ax`，角加速度使用 `angular_acceleration` | 同上 |
| 直線運動的[質量](mechanical.md#質量-mass)，水平 | 角度與角速度接常數 0，加速度接到 `ax` | |
| 垂直的電梯或升降台 | 角度與角速度接常數 0，向上的加速度接到 `ay` | |

這些元件要先開啟「輸出加速度」或「輸出角加速度」。滑車的加速度漏接時不會提示，讀值會像滑車固定不動。

### 加上誤差與取樣

三個輸出各接一個[感測器特性](sensors.md)，因為加速度計與陀螺儀的規格不同。例如 ±2 g、16 位元的加速度計，每 g 是 16384 格，每秒取樣 100 次：

| 參數 | 填入 |
|---|---|
| `bias` | 偏移，例如 `30 mg_0` |
| `density` | 雜訊密度，例如 `200 ug_0/Hz**0.5`，並把 `noise` 設為 `density` |
| `resolution` | 1/16384 = `0.061035 mg_0` |
| `limit`、`lower`、`upper` | `both`、`-2 g_0`、`1.99994 g_0` |
| `period` | `0.01` |

陀螺儀的偏移可以寫 `1 deg/s`，雜訊密度寫 `0.005 deg/s/Hz**0.5`。這些數字只是示範寫法，請查所用產品的資料手冊。

### 求傾角

- **加速度計**：靜止時 `傾角 = atan2(fx, fy)`（逆時針為正），以[數學函數](math.md)的 `atan2` 計算。**移動或擺動時不正確**，見下方的例子。
- **陀螺儀**：積分得到角度，不受加速度影響，但是偏移會使角度一直增加。
- **互補濾波**：`估計角度的變化率 = gyro + k × (atan2(fx, fy) − 估計的角度)`，以加減、增益與[積分](continuous.md#積分-integrator)組成。`k` 越小，越不受加速度影響；陀螺儀的偏移 `b` 造成的固定誤差是 `b / k`。`atan2` 在 ±180° 之間跳動，這個方法只適合不會翻轉的物體。
- 輸入以順時針為正時，估計的角度和輸入的正負號相反。實體的 IMU 也一樣，接到控制器前須先變號。

### 使用時注意

- **代數迴路**：加速度計的讀值在同一時刻受到力的影響，直接回授到力會形成代數迴路，在迴路中加入[單位延遲](discrete.md#單位延遲-unit_delay)。只使用陀螺儀時沒有這個問題。
- 物體碰到擋塊時加速度很大，實際的讀值還取決於安裝方式的彈性，只能當作估計。
- **只有平面運動**，沒有三維的姿態與磁力計；也沒有軸間的互相影響、陀螺儀受加速度的影響、溫度漂移，以及偏移隨時間緩慢改變。
- 執行中可以調整安裝角度與重力加速度。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體的一部分；目前也還沒有讀取實體 IMU 的硬體 I/O 模組。

## 例子

擺長 0.3 m 的單擺由 90° 放開，IMU 裝在擺錘上。擺錘只受到桿子沿桿方向的拉力，因此 x 軸的讀值一直是 0，由加速度計算出的「傾角」也是 0，和實際的角度完全不同。最低點的 y 軸讀到 3 g，其中 2 g 是向心加速度。

```python
import math

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
swing = model.add(
    "labcontrol.mechanical.pendulum",
    "單擺",
    {"length": 0.3, "initial_angle": Quantity(90, "deg"), "acceleration": True},
)
imu = model.add("labcontrol.sensors.imu", "IMU", {"y": Quantity(-30, "cm")})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 4})
model.connect((swing, "angle"), (imu, "angle"))
model.connect((swing, "w"), (imu, "w"))
model.connect((swing, "acceleration"), (imu, "angular_acceleration"))
for i, source in enumerate([(swing, "angle"), (imu, "fx"), (imu, "fy"), (imu, "gyro")], 1):
    model.connect(source, (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.001") as simulation:
    simulation.run("1")
angle, fx, fy, gyro = (s.values for s in simulation.result["紀錄"].series)
g = 9.80665
for k in (0, 200, 324, 500):
    print(
        f"{k:3d} ms：角度 {math.degrees(angle[k]):5.1f}°，x 軸 {abs(fx[k]) / g:.2f} g，"
        f"y 軸 {abs(fy[k]) / g:.2f} g，陀螺儀 {math.degrees(gyro[k]):6.1f}°/s"
    )
```

輸出：

```text
  0 ms：角度  90.0°，x 軸 0.00 g，y 軸 0.00 g，陀螺儀    0.0°/s
200 ms：角度  53.1°，x 軸 0.00 g，y 軸 1.80 g，陀螺儀 -359.1°/s
324 ms：角度   0.1°，x 軸 0.00 g，y 軸 3.00 g，陀螺儀 -463.3°/s
500 ms：角度 -69.4°，x 軸 0.00 g，y 軸 1.05 g，陀螺儀 -274.7°/s
```
