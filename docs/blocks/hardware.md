# 硬體 I/O 模組

類型代號都以 `labcontrol.hardware.` 開頭。輸入埠是 `u`，輸出埠是 `y`，都是純量。

> **尚未實機驗證。** 圖形介面可以使用模擬值，或[連接模擬裝置與控制板](../USER_GUIDE.md#連接裝置)；命令列一律使用模擬值。

## 共同規則

- **同一個模型可以切換**：模型不必修改。沒有連接裝置時，輸入模組輸出接到 `u` 的「模擬值」；連接裝置時改用實際的讀值，接到 `u` 的訊號不再使用。兩種情形的取樣時刻與範圍相同。
- **建議的接法**：控制器 → 輸出模組 → 受控體的模型 → 輸入模組 → 控制器。連接裝置時，受控體的模型仍會同時計算，可以和讀值比較；但它不再受到回授修正，不穩定的受控體模型會發散而使執行停止，這時請先移除它。
- **輸入模組的 `u` 可以不接**，此時模擬值是 0 或假。輸出模組的 `y` 沒有接時會出現「輸出沒有使用」的警告，可以忽略。
- **取樣**：只在偏移、偏移 + 週期、偏移 + 2 × 週期……和裝置交換資料，兩次之間保持不變。週期與偏移須是模擬步長的整數倍。步長可以遠小於取樣週期，讓受控體算得夠準確，又不必每一步都通訊。
- **範圍**：超出上下限的數值停在上下限。NaN 與無限大照原樣輸出，連接裝置時會因此停用輸出並停止執行。
- **輸出值**：`y` 是模型要求的命令。連接裝置時，安全管理還會套用使用者設定的上下限與變化率；輸出沒有啟用時不送出。因此實際的輸出可能和 `y` 不同。
- **通道**：預設名稱和模擬裝置相同。模型只記錄這裡的名稱，連接埠、腳位的對應、安全值與限制都屬於各台電腦的設定，不存入模型檔。同一個輸出通道不可由兩個模組使用；輸入通道可以。
- 所有參數都不能在執行中調整。

連接裝置前會檢查：裝置有這個通道、種類與單位相同，且模組的上下限在裝置的範圍以內。例如 ESP32 的腳位是 3.3 V，模組的上限就要改成 3.3 V 以下，否則模擬與實機的結果會不同。

## 類比輸入 `analog_input`

讀取電壓，單位 V。沒有模擬解析度與雜訊；需要時在模擬值之前接上[感測器特性](sensors.md)，感測器本身見[輸出電壓或電流的感測器](transducers.md)；連接裝置後改用實際的讀值，不會重複計入。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `AI0` | 以英文字母開頭，只含英文字母、數字與底線 |
| `minimum` | 下限 | 0 V | 必須小於上限 |
| `maximum` | 上限 | 5 V | |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

## 類比輸出 `analog_output`

輸出電壓，單位 V。Arduino Uno 等板子沒有真正的類比輸出，須改用 PWM 輸出。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `AO0` | 同類比輸入 |
| `minimum` | 下限 | 0 V | 必須小於上限 |
| `maximum` | 上限 | 5 V | |
| `period` | 取樣週期 | 0.1 s | 連接裝置時，最長是命令時限的一半（預設 0.25 s） |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

## 數值輸入 `value_input`

讀取裝置已經換算好的數值，例如溫度、壓力、轉速，以及沒有單位的暫存器。單位可以選擇；電壓使用類比輸入也可以。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `IN0` | 同類比輸入 |
| `unit` | 單位 | `1` | 通道的 SI 單位，例如 `K`、`Pa`、`rad/s`；沒有單位時填 `1`，溫差填 `delta_degC` |
| `minimum` | 下限 | 0 | 必須小於上限。只填數字時使用上面的單位，也可以填 `20 degC`、`2 bar` |
| `maximum` | 上限 | 1 | 同下限 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- **單位只接受 SI**。模型中的訊號都是 SI，因此填 `degC`、`bar` 或 `rpm` 時會說明應改填的單位；上下限仍然可以用這些單位填寫。這樣上限填 10 時，不會分不出是 10 bar 或 10 Pa。
- **`K` 是絕對溫度**，下限不可低於 0 K。上下限一個以 °C 填寫、另一個只填數字時會出現警告，因為 0 是 −273.15 °C。
- **單位檢查**：上下限或接入的訊號不是同一種量時，檢查模型會出現警告。
- 裝置的通道必須使用相同大小的單位，例如 Ω 與 ohm 可以，Pa 與 kPa 不可以。不會自動換算。
- 在裝置端它屬於類比通道，因此「連接裝置」顯示為類比輸入與它的單位。**模擬裝置**會依模型加上相同名稱、單位與範圍的通道；和通用的通道同名時，名稱後面加上底線。

## 數值輸出 `value_output`

輸出數值，例如轉速或溫度的設定值。規則和[數值輸入](#數值輸入-value_input)相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `OUT0` | 同類比輸入 |
| `unit` | 單位 | `1` | 同數值輸入 |
| `minimum` | 下限 | 0 | 同數值輸入 |
| `maximum` | 上限 | 1 | 同數值輸入 |
| `period` | 取樣週期 | 0.1 s | 同類比輸出 |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

連接裝置時填寫的安全值、上下限與變化率都使用 SI，例如溫度設定值的安全值 25 °C 要填 298.15。

## 數位輸入 `digital_input`

讀取布林訊號。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `DI0` | 同類比輸入 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns；比週期短的脈波可能漏掉 |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

## 數位輸出 `digital_output`

輸出布林訊號。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `DO0` | 同類比輸入 |
| `period` | 取樣週期 | 0.1 s | 同類比輸出 |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

## PWM 輸出 `pwm_output`

命令是 0 到 1 的占空比，超出時停在 0 或 1。模擬時輸出占空比本身，不模擬高頻的切換。PWM 的頻率目前不能設定。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `PWM0` | 同類比輸入 |
| `period` | 取樣週期 | 0.1 s | 多久更新一次占空比，不是 PWM 的頻率 |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

## 伺服輸出 `servo_output`

命令是脈寬，單位 s：裝置每 20 ms 輸出一個這個寬度的脈波，用來控制 SG90 等位置伺服。模擬時輸出脈寬本身，可以接到[位置伺服](actuators.md#位置伺服-position_servo)模組。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `SERVO0` | 同類比輸入 |
| `minimum` | 最短脈寬 | 1 ms | 必須大於 0，且小於最長脈寬 |
| `maximum` | 最長脈寬 | 2 ms | 控制板可以使用 0.5 到 2.5 ms |
| `period` | 取樣週期 | 0.1 s | 多久更新一次命令，不是脈波的週期；短於 20 ms 沒有幫助 |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- **0 代表停止脈波**，不會變成最短脈寬。其他超出範圍的命令（包含負數）停在最短或最長脈寬。
- **停止脈波不是煞車**：多數類比伺服停止後不再出力，有負載時可能落下；有些數位伺服會保持最後的位置。需要保持時，把安全值設為那個位置的脈寬。
- **變化率**以每秒改變多少脈寬（s/s）計算。例如 0.5 ms 對應 45° 時，每秒 0.001 大約是每秒 90°。停止脈波後不知道實際的角度，因此下一個脈寬直接送出，不受變化率限制，伺服會以全速轉到那裡。回到不是 0 的安全值時也是全速。
- 脈寬太短或太長會使伺服頂住機構的端點，持續頂住可能燒毀。先使用 1 到 2 ms，確認後再加大。

## 計數輸入 `counter_input`

讀取計數器的累計值，例如控制板對編碼器 A、B 相的計數。接到[編碼器換算](encoder.md#編碼器換算-encoder_reading)得到角度與轉速。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `channel` | 通道 | `CNT0` | 同類比輸入 |
| `range` | 計數的範圍 | `signed` | `signed`：有正負號的整數；`unsigned`：沒有負數的整數 |
| `bits` | 位元數 | 16 | 8 到 48，須和裝置的計數器相同；控制板的通訊協定最多 32 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- **到達上下限時由另一端繼續**，不會停住：16 位元有正負號時，32767 再加 1 是 −32768。模擬值也依相同的規則處理，因此模擬與實機的溢位相同；不是整數的模擬值取最接近的整數。
- **範圍必須和裝置完全相同**，較大也不行，因為溢位的位置不同時，換算後的位移會錯誤。不同時不能連線。「編碼器換算」的範圍與位元數也要填相同的數值；這一項不會自動檢查。
- **略過讀取不會遺失脈波**：計數留在裝置端，下一次讀到的仍是累計值。條件是兩次成功的讀取之間，移動不到範圍的一半。角度仍然正確，但「編碼器換算」以固定的取樣週期計算轉速，因此略過週期後的那一次轉速會偏高。
- **讀取逾時**：執行會停止並說明原因，和其他輸入相同。控制板重新開機時計數歸零，會視為連線中斷，不會當成轉回原點。
- **模擬裝置**依模型加上相同名稱與範圍的通道，讀值填入累計的整數，可以超出範圍。
- 計數不能套用校正，也不能加入雜訊。單圈的絕對式編碼器每轉的格數是 2 的次方時，選 `unsigned` 與對應的位元數；不是時改用[數值輸入](#數值輸入-value_input)。
- **控制板**：韌體 0.4.0 以上可以讀取編碼器的 A、B 兩相，Uno 每秒最多 40,000 個計數（模擬器的結果）。腳位、上拉電阻與最高頻率見[韌體的計數通道](../FIRMWARE.md#計數通道)。由控制板計算控制器時，24 位元以內的計數可以直接交給[編碼器換算](encoder.md#在控制板上計算)。**尚未實機驗證**，由使用者執行的測試見 [R4](../hw_tests/R4.md)。

## 例子

比例控制器把時間常數 1 s 的系統控制在 2 V，每 0.1 s 取樣一次，步長 0.01 s。先以模擬值執行，再把同一個模型接到模擬裝置；裝置的 `A0` 固定為 1.5 V，因此控制量固定是 `4 × (2 - 1.5) = 2` V。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

model = Model(load_library())
target = model.add("labcontrol.sources.constant", "目標", {"value": 2})
error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
gain = model.add("labcontrol.math.gain", "比例", {"gain": 4})
output = model.add("labcontrol.hardware.analog_output", "致動")
plant = model.add("labcontrol.continuous.transfer_function", "受控體")
sensor = model.add("labcontrol.hardware.analog_input", "量測")
scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
for source, port in [
    (target, (error, "u1")),
    (sensor, (error, "u2")),
    (error, (gain, "u")),
    (gain, (output, "u")),
    (output, (plant, "u")),
    (plant, (sensor, "u")),
    (sensor, (scope, "u1")),
    (output, (scope, "u2")),
]:
    model.connect((source, "y"), port)


def show(title, result):
    print(title)
    record = result["示波器"]
    for i in range(0, 6):
        reading, command = (s.values[i] for s in record.series)
        print(f"  {record.time[i]:.1f} s：讀值 {reading:.3f} V、命令 {command:.3f} V")


with Simulation(compile_model(model), step=0.01) as simulation:
    simulation.run(0.5)
show("模擬值", simulation.result)

channels = (
    ChannelSpec("A0", ChannelKind.ANALOG, Direction.INPUT, 0, 5, "V"),
    ChannelSpec("DAC", ChannelKind.ANALOG, Direction.OUTPUT, 0, 5, "V"),
)
device = SimulatedDevice(channels=channels)
device.set_input("A0", 1.5)
simulation = Simulation(compile_model(model), step=0.01)
with SafeOutputs(device, {"DAC": OutputLimit(safe=0, rate=50)}) as outputs:
    realtime = RealTime(outputs, {"AI0": "A0", "AO0": "DAC"})
    execution = Execution(simulation, 0.5, realtime=realtime)
    outputs.connect(*realtime.inputs(simulation.plan))
    outputs.enable()  # 接上實機時，須由操作者確認安全後才啟用
    with execution:
        execution.start()
        execution.wait()
show("模擬裝置", simulation.result)
print(f"結束後的輸出：{device.output('DAC'):.1f} V")
```

輸出：

```text
模擬值
  0.0 s：讀值 0.000 V、命令 5.000 V
  0.1 s：讀值 0.476 V、命令 5.000 V
  0.2 s：讀值 0.906 V、命令 4.375 V
  0.3 s：讀值 1.236 V、命令 3.054 V
  0.4 s：讀值 1.409 V、命令 2.362 V
  0.5 s：讀值 1.500 V、命令 2.000 V
模擬裝置
  0.0 s：讀值 1.500 V、命令 2.000 V
  0.1 s：讀值 1.500 V、命令 2.000 V
  0.2 s：讀值 1.500 V、命令 2.000 V
  0.3 s：讀值 1.500 V、命令 2.000 V
  0.4 s：讀值 1.500 V、命令 2.000 V
  0.5 s：讀值 1.500 V、命令 2.000 V
結束後的輸出：0.0 V
```

第二個例子讀取溫度並輸出加熱功率：單位選擇 K 與 W，範圍以 °C 填寫。模擬裝置的通道由模型產生，讀值固定為 50 °C，因此功率是 `2 × (60 - 50) = 20` W。

```python
from labcontrol.apps.hardware import needs, simulated_channels
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

model = Model(load_library())
target = model.add("labcontrol.sources.constant", "目標", {"value": Quantity(60, "degC")})
error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
gain = model.add("labcontrol.math.gain", "比例", {"gain": Quantity(2, "W/K")})
limits = {"minimum": Quantity(0, "degC"), "maximum": Quantity(100, "degC")}
sensor = model.add("labcontrol.hardware.value_input", "溫度", {"unit": "K", **limits})
heater = model.add("labcontrol.hardware.value_output", "功率", {"unit": "W", "maximum": 40})
scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
model.connect((target, "y"), (error, "u1"))
model.connect((sensor, "y"), (error, "u2"))
model.connect((error, "y"), (gain, "u"))
model.connect((gain, "y"), (heater, "u"))
model.connect((sensor, "y"), (scope, "u1"))
model.connect((heater, "y"), (scope, "u2"))

simulation = Simulation(compile_model(model), step=0.1)
device = SimulatedDevice(channels=simulated_channels(needs(simulation.plan)))
device.set_input("IN0", 323.15)
with SafeOutputs(device, {"OUT0": OutputLimit(safe=0, rate=1000)}) as outputs:
    realtime = RealTime(outputs)
    execution = Execution(simulation, 0.2, realtime=realtime)
    outputs.connect(*realtime.inputs(simulation.plan))
    outputs.enable()  # 接上實機時，須由操作者確認安全後才啟用
    with execution:
        execution.start()
        execution.wait()
for series in simulation.result["示波器"].series:
    print(f"{series.name}：{series.values[-1]:.2f} {series.unit}")
```

輸出：

```text
溫度：323.15 K
功率：20.00 W
```

第三個例子以計數輸入讀取編碼器。每轉 400 格，裝置每秒轉 2 圈；8 位元的計數器（−128 到 127）不到半秒就溢位，換算的角度仍然連續。

```python
import math

from labcontrol.apps.hardware import needs, simulated_channels
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.safety import SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

model = Model(load_library())
counter = {"range": "signed", "bits": 8, "period": 0.1}
count = model.add("labcontrol.hardware.counter_input", "計數", counter)
reading = model.add("labcontrol.sensors.encoder_reading", "換算", {"pulses": 100, **counter})
scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
model.connect((count, "y"), (reading, "count"))
model.connect((count, "y"), (scope, "u1"))
model.connect((reading, "angle"), (scope, "u2"))

simulation = Simulation(compile_model(model), step=0.1)
device = SimulatedDevice(channels=simulated_channels(needs(simulation.plan)))
samples = iter(range(0, 1000, 80))  # 每 0.1 秒 80 格；以讀取的次序代替實際的時間
device.set_input("CNT0", lambda t: next(samples))
with SafeOutputs(device, {}) as outputs:
    execution = Execution(simulation, 0.5, realtime=RealTime(outputs))
    outputs.connect("CNT0")
    with execution:
        execution.start()
        execution.wait()
record = simulation.result["示波器"]
for t, seen, angle in zip(record.time, *(s.values for s in record.series), strict=True):
    print(f"{t:.1f} s：計數 {seen:4.0f}，角度 {math.degrees(angle):3.0f}°")
```

輸出：

```text
0.0 s：計數    0，角度   0°
0.1 s：計數   80，角度  72°
0.2 s：計數  -96，角度 144°
0.3 s：計數  -16，角度 216°
0.4 s：計數   64，角度 288°
0.5 s：計數 -112，角度 360°
```
