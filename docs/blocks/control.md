# 控制器模組

類型代號都以 `labcontrol.control.` 開頭。

## PID `pid`

並聯式 PID：比例、積分、微分三項各自計算後相加，再限制輸出。

輸出 = `kp`·e + `ki`·∫e dt + `kd`·(濾波後的微分)，其中誤差 e = 設定值 − 量測值

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `kp` | 比例增益 | 1 | 受控體為反向動作時（例如冷卻），三個增益都填負值 |
| `ki` | 積分增益 | 0 | 教科書以積分時間 Ti 表示時，`ki` = `kp` / Ti |
| `kd` | 微分增益 | 0 | 以微分時間 Td 表示時，`kd` = `kp` × Td |
| `filter_time` | 微分濾波時間 | 0.01 s | 微分項是 `kd`·s / (`filter_time`·s + 1)；連續執行且 `kd` 不為 0 時必須大於 0 |
| `derivative_on` | 微分對象 | `error` | `error` 誤差；`measurement` 量測值，設定值跳變時微分不會產生突波 |
| `initial_integral` | 積分項初始值 | 0 | 開始時的積分項，單位與輸出相同 |
| `limit` | 輸出限制 | `none` | `none` 沒有限制、`upper` 只有上限、`lower` 只有下限、`both` 上下限都有 |
| `lower` | 下限 | -1 | 使用時必須小於上限 |
| `upper` | 上限 | 1 | |
| `anti_windup` | 抗積分飽和 | `clamping` | `clamping` 暫停積分、`back_calculation` 反算修正、`none` 不使用 |
| `tracking_time` | 追蹤時間 | 1 s | 只用於反算修正；越短，積分項修正越快 |
| `manual_start` | 切到手動時 | `hold` | `hold` 由目前輸出接續、`direct` 直接使用手動輸入 |
| `timing` | 執行方式 | `continuous` | `continuous` 連續、`discrete` 離散（與實際的數位控制器相同） |
| `period` | 取樣週期 | 0.01 s | 只用於離散執行，須是步長的整數倍 |

執行中可以調整三個增益、濾波時間、上下限與追蹤時間。調整 `ki` 不影響已累積的積分項；調整 `kp` 或 `kd` 時，輸出會隨當下的誤差改變。

### 埠

都是純量。沒有指定單位，檢查模型時會提示無法核對。

| 埠 | 名稱 | 說明 |
|---|---|---|
| `setpoint` | 設定值 | 必接 |
| `measurement` | 量測值 | 必接，單位與設定值相同 |
| `auto` | 自動 | 布林；真是自動，假是手動。未連接時是自動 |
| `manual` | 手動輸入 | 手動時的輸出值。未連接時是 0 |
| `y` | 輸出 | 手動時也受上下限限制 |

設定值與量測值會立即影響輸出。受控體若也沒有延遲（例如只有增益），會形成代數迴路而無法模擬。

### 抗積分飽和

輸出停在上下限時，若積分項繼續累積，誤差反向後要先抵消累積的量，輸出才會離開。有設定輸出限制時，兩種方法都能避免：

- **暫停積分**：輸出已到界限，而且繼續積分只會更超出時停止累積。不需要設定參數。
- **反算修正**：把「限制後 − 限制前」的差除以追蹤時間，加到積分的輸入。追蹤時間通常取在微分時間 Td 與積分時間 Ti 之間；使用定步長求解器時不可短於步長，否則可能發散。

連續執行時，暫停積分只在主要時間步判斷，因此最多晚一個步長恢復；誤差與步長成正比，需要準確時縮小步長。

輸出貼著界限時，暫停積分會在停止與恢復之間交替，輸出因此在界限內側有小幅波動，步長或取樣週期越長越明顯。需要平滑的輸出時改用反算修正。

致動器的極限應設在 PID 的上下限。若改接一個[飽和](nonlinear.md#飽和-saturation)模組，PID 不知道輸出被限制，抗積分飽和不會作用。

### 手動與自動切換

- **手動切到自動**：設定積分項，使輸出由手動時的值接續。`ki` 為 0 時這個積分項不會再改變，輸出會一直帶著它。
- **自動切到手動**：預設由目前的輸出接續，之後跟著手動輸入的**變化量**移動，因此輸出與手動輸入可能相差一個固定值，直到下次切換。需要輸出等於手動輸入時改用 `direct`，但切換時會跳變。
- 一開始就是手動時，輸出等於手動輸入。
- 切換當下的那一筆仍是切換前的輸出，連續執行時緊接著改變，離散執行時到下一個取樣時刻才改變。

### 計算方式

- **開始時**：微分對象是誤差時，視為開始前誤差是 0，因此設定值與量測值不同就會有微分突波，與轉移函數的步階響應相同。對象是量測值時，視為量測值原本就不變，沒有突波。
- **連續執行**：`rk4` 的步長不可比濾波時間長太多（超過約 2.7 倍會發散），建議不超過濾波時間。`kd` 為 0 時不計算濾波器，沒有這個限制。
- **離散執行**：積分用前向差分，輸出使用到前一次取樣為止的累積；微分用後向差分，因此濾波時間可以是 0。取樣週期 h 時，轉移函數是 `kp` + `ki`·h / (z − 1) + `kd`·(z − 1) / ((`filter_time` + h)·z − `filter_time`)。反算修正的追蹤時間短於 h 時以 h 計算。
- 變步長求解會停在輸出到達上下限的時刻；暫停積分期間除外。

## 例子

設定值先是達不到的 3，10 秒後改為 1；輸出上限是 2。沒有抗積分飽和時，輸出一直停在上限；使用時立即反應。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

STEP = {"step_time": 10, "initial_value": 3, "final_value": 1}
LIMITS = {"limit": "both", "lower": -2, "upper": 2}


def simulate(anti_windup):
    model = Model(load_library())
    target = model.add("labcontrol.sources.step", "設定值", STEP)
    pid = model.add(
        "labcontrol.control.pid",
        "控制器",
        {"kp": 2, "ki": 1.5, **LIMITS, "anti_windup": anti_windup},
    )
    plant = model.add("labcontrol.continuous.transfer_function", "受控體")
    scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
    model.connect((target, "y"), (pid, "setpoint"))
    model.connect((plant, "y"), (pid, "measurement"))
    model.connect((pid, "y"), (plant, "u"))
    model.connect((pid, "y"), (scope, "u1"))
    model.connect((plant, "y"), (scope, "u2"))
    with Simulation(compile_model(model), step="0.01") as simulation:
        simulation.run(20)
    return simulation.result["紀錄"]


for name in ("none", "clamping"):
    record = simulate(name)
    output, value = (series.values for series in record.series)
    print(name)
    for second in (10, 11, 15, 20):
        k = second * 100
        print(f"  {record.time[k]:.0f} s：控制器輸出 {output[k]:.3f}、受控體 {value[k]:.3f}")
```

輸出：

```text
none
  10 s：控制器輸出 2.000、受控體 2.000
  11 s：控制器輸出 2.000、受控體 2.000
  15 s：控制器輸出 2.000、受控體 2.000
  20 s：控制器輸出 1.431、受控體 1.820
clamping
  10 s：控制器輸出 -2.000、受控體 2.000
  11 s：控制器輸出 0.568、受控體 0.682
  15 s：控制器輸出 0.985、受控體 0.960
  20 s：控制器輸出 0.999、受控體 0.998
```
