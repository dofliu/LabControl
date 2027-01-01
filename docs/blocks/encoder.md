# 編碼器

類型代號都以 `labcontrol.sensors.` 開頭，在模組面板的「感測與致動」。

- **編碼器**把軸的角度換成計數，接在受控體之後。
- **編碼器換算**把計數換算成角度與角速度，接在控制器之前。它代表控制程式的計算，不是硬體。

兩者分開，才能看出解析度、溢位與轉速計算方式的影響。預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

## 共同的參數

兩個模組的「每轉脈波數」「解碼倍數」「反向」「計數的範圍」「位元數」須填相同的數值。不同時不會提示，換算的角度會差固定的倍數、方向相反，或在溢位時跳動。

**每轉的計數** = 每轉脈波數 × 解碼倍數。例如 1000 脈波、4 倍是 4000 格，每格 0.09°。資料手冊的用語不一致：PPR 與線數多半是一個相位的脈波數；CPR 有時是脈波數，有時已經乘以 4，須確認後再填。

**計數的範圍**決定計數器到達上下限時如何繼續：

| 選項 | 範圍 | 用於 |
|---|---|---|
| `signed` | 16 位元時是 −32768 到 32767，再加 1 是 −32768 | 程式中的 `int16_t`、`int32_t` |
| `unsigned` | 16 位元時是 0 到 65535，再加 1 是 0 | 沒有負數的硬體計數器 |
| `turn` | 0 到每轉的計數減 1 | 單圈的絕對式編碼器 |
| `none` | 沒有限制 | 不需要考慮溢位時 |

## 編碼器 `encoder`

`計數 = 四捨五入((角度 − 零點角度) × 每轉的計數 / 2π)`，再依起點、方向與範圍調整。輸入 `angle` 是角度（rad，可以超過一轉），輸出 `count` 是計數。只在取樣時刻讀取，兩次取樣之間保持不變。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `pulses` | 每轉脈波數 | 1000 | 1 到 10,000,000；絕對式編碼器填每轉的格數，例如 12 位元是 4096 |
| `decoding` | 解碼倍數 | `4` | `4`、`2` 或 `1`；絕對式編碼器選 `1` |
| `reversed` | 反向 | 否 | 角度增加時計數減少，例如 A、B 兩相對調 |
| `range` | 計數的範圍 | `signed` | `signed`、`unsigned`、`turn` 或 `none`，見上方 |
| `bits` | 位元數 | 16 | 8 到 48；範圍是 `signed` 或 `unsigned` 時使用 |
| `reference` | 計數的起點 | `start` | `start`：第一次取樣時是 0，用於增量式；`zero`：在零點角度是 0，用於絕對式，或已經回到原點的增量式 |
| `zero` | 零點角度 | 0 rad | 第 0 格中央的角度；起點是 `start` 時只影響每一格的邊界在哪裡 |
| `period` | 取樣週期 | 0.1 s | 讀取計數的週期，至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- **誤差**：起點是 `zero` 時，計數代表的角度和真實的角度相差最多半格；起點是 `start` 時最多一格，因為開始的位置也不一定在一格的中央。
- **每一格的中央是整數**，因此靜止在刻度上的軸不會在兩格之間來回跳動。停在兩格的邊界時，很小的振動仍會使計數來回改變，和實體相同。
- **直線位移**：光學尺或拉線式編碼器先以[增益](math.md#增益-gain)換成角度，倍率是 2π 除以每轉（或每個週期）的距離。
- **不會漏掉脈波**：計數只由角度決定。實體的計數方式有最高頻率，須自行核對：每秒的計數 = 轉速（rpm）/ 60 × 每轉的計數，例如 3000 rpm、4000 格是每秒 200,000 次，以中斷計數的控制板可能來不及。
- 沒有包含索引脈波（Z 相）、A 與 B 相的波形、刻度不均勻與聯軸器的彈性。讀取後才延遲的系統，在後面接[單位延遲](discrete.md#單位延遲-unit_delay)。
- **線性化**的結果是 0，因為計數一格一格改變。設計控制器時，把輸入與輸出選在受控體的兩端。

## 編碼器換算 `encoder_reading`

輸入 `count` 是計數，輸出 `angle` 是角度（rad，連續累計，不受溢位影響），`w` 是角速度（rad/s）。

- `展開的計數 = 收到的計數 + 整數 × 溢位的範圍`，取最接近前一次的數值
- `角度 = 零點角度 ± 展開的計數 × 2π / 每轉的計數`
- `角速度 = (角度 − 前 span 次取樣的角度) / (span × 取樣週期)`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `pulses` | 每轉脈波數 | 1000 | 和編碼器相同 |
| `decoding` | 解碼倍數 | `4` | 和編碼器相同 |
| `reversed` | 反向 | 否 | 和編碼器相同時，角度的方向和真實的相同 |
| `range` | 計數的範圍 | `signed` | 和編碼器相同 |
| `bits` | 位元數 | 16 | 和編碼器相同 |
| `zero` | 零點角度 | 0 rad | 計數是 0 時的角度；執行中可以調整 |
| `span` | 計算轉速的間隔 | 1 | 和幾次取樣之前的角度相比，1 到 10,000 |
| `period` | 取樣週期 | 0.1 s | 須和編碼器相同 |
| `offset` | 取樣偏移 | 0 s | 須和編碼器相同 |

### 轉速的解析度

轉速由計數的差得到，只能是這個數值的整數倍：

`每格的轉速（rpm） = 60 / (每轉的計數 × 取樣週期 × span)`

例如 4000 格、每 1 ms 取樣、`span` 是 1 時，每格是 15 rpm：實際是 100 rpm 時，讀值在 90 與 105 rpm 之間跳動。平均仍是 100 rpm，但控制器的微分會放大這些跳動。

- **加大 `span`**：設為 10 時每格是 1.5 rpm。得到的是這段時間的平均，約晚 `span × 取樣週期 / 2`，也就是 5 ms。太大時迴路會不穩定。
- 取樣週期加倍也有相同的效果，但控制器也變慢。
- 轉速很低時，以計時器量測兩個脈波的間隔較準確；這個模組沒有包含。

### 使用時注意

- **兩次取樣之間的轉動必須小於溢位範圍的一半**，否則會被當成反方向轉動，而且無法察覺。16 位元、4000 格時是 8 轉；`turn` 只有半轉，每 10 ms 取樣時，轉速必須低於 3000 rpm。
- **起始的圈數**：第一次收到的計數直接換算，開始之前視為靜止。計數由 0 起算時，角度是由開始位置起算的轉動量，不是真實的角度。
- **線性化**：角度是固定的倍率，轉速是差分。
- 裝置的計數以[計數輸入](hardware.md#計數輸入-counter_input)讀取，範圍與位元數須填相同的數值；控制板的接線與最高頻率見[韌體的計數通道](../FIRMWARE.md#計數通道)，解碼倍數是 4。
- **控制板**：可以[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)（尚未實機驗證），計數的範圍須在 2^24（16,777,216）個以內，也就是 24 位元以下，見下一節。

### 在控制板上計算

控制板以單精度接收計數，只有 2^24 以內的整數是準確的。

- **不能轉換的範圍**：「沒有限制」、25 位元以上，以及每轉超過 2^24 格的 `turn` 會被拒絕。控制板預設的 16 位元可以使用。
- **計數器是 32 位元或沒有限制時**：在子系統外以[數學函數](math.md#數學函數-function)的「餘數」除以 65536，子系統內的編碼器換算選 `unsigned`、16 位元。轉速相同；開始時的計數不在 0 到 65535 之間時，角度會相差固定的整數個 65536 格。兩次取樣之間的移動改為必須小於 32,768 格。
- **轉速**由每次取樣的移動量計算，不受累計的計數影響，長時間轉動也不會變差。
- **角度**是單精度，累計超過 2^24 格（每轉 4000 格時約 4194 轉）後，一格的變化可能看不出來。累計本身沒有誤差，轉回來時角度仍然正確。
- **記憶體**：約 35 個位元組，`span` 每加 1 再多 4 個；Uno 的 `span` 最多約 80，和其他模組一起使用時更少。

## 例子

12 V 直流馬達接上 500 脈波、4 倍解碼的編碼器，以 8 位元的計數器（−128 到 127）讀取。計數一再溢位，換算的角度仍然正確。

```python
import math

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
supply = model.add("labcontrol.sources.constant", "電源", {"value": Quantity(12, "V")})
load = model.add("labcontrol.sources.constant", "負載", {"value": Quantity(20, "mN*m")})
motor = model.add("labcontrol.motors.dc_motor", "馬達")
disc = {"pulses": 500, "bits": 8, "period": 0.001}
encoder = model.add("labcontrol.sensors.encoder", "編碼器", disc)
reading = model.add("labcontrol.sensors.encoder_reading", "換算", {**disc, "span": 10})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 5})
model.connect((supply, "y"), (motor, "v"))
model.connect((load, "y"), (motor, "t1"))
model.connect((motor, "angle"), (encoder, "angle"))
model.connect((encoder, "count"), (reading, "count"))
for port, source in enumerate(
    [(motor, "angle"), (encoder, "count"), (reading, "angle"), (motor, "w"), (reading, "w")], 1
):
    model.connect(source, (scope, f"u{port}"))

with Simulation(compile_model(model), step="0.0001") as simulation:
    simulation.run("0.5")
angle, count, seen, w, speed = (s.values for s in simulation.result["紀錄"].series)
rpm = 60 / math.tau
for k in (0, 200, 1000, 5000):
    print(
        f"{k / 10:3.0f} ms：{math.degrees(angle[k]):6.1f}°，計數 {count[k]:4.0f}，"
        f"換算 {math.degrees(seen[k]):6.1f}°；"
        f"{w[k] * rpm:4.0f} rpm，換算 {speed[k] * rpm:4.0f} rpm"
    )
```

輸出：

```text
  0 ms：   0.0°，計數    0，換算    0.0°；   0 rpm，換算    0 rpm
 20 ms：  52.6°，計數   36，換算   52.6°； 832 rpm，換算  651 rpm
100 ms： 810.5°，計數 -105，換算  810.5°；1967 rpm，換算 1944 rpm
500 ms：5903.3°，計數   28，換算 5903.3°；2139 rpm，換算 2139 rpm
```
