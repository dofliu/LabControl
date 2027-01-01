# 感測模組

類型代號都以 `labcontrol.sensors.` 開頭，在模組面板的「感測與致動」。本頁是感測器特性；[編碼器](encoder.md)、[IMU](imu.md)與[輸出電壓或電流的感測器](transducers.md)另有說明。

## 感測器特性 `characteristics`

把模型算出的真實數值變成感測器的讀值，用來檢查控制器在有誤差、雜訊與延遲時是否仍然正常。接在受控體與控制器之間；輸入 `u` 是真實值，輸出 `y` 是讀值，都是純量，單位和輸入相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `gain_error` | 倍率誤差 | 0 | 讀值多出的比例，可以輸入 `2 %` 或負值；由基準值起算 |
| `bias` | 偏移 | 0 | 固定加上的誤差 |
| `noise` | 雜訊的定義 | `std` | `std` 是每次取樣的標準差，`density` 是密度；差別見[取樣週期與雜訊](sources.md#取樣週期與雜訊) |
| `std` | 標準差 | 0 | 以標準差定義時使用，0 表示沒有雜訊 |
| `density` | 雜訊密度 | 0 | 以密度定義時使用，例如 `20 uV/Hz**0.5` |
| `seed` | 種子 | 0 | 0 以上的整數，見[可以重現](sources.md#可以重現) |
| `delay` | 延遲 | 0 s | 必須是取樣週期的整數倍，最多 10,000 倍 |
| `resolution` | 解析度 | 0 | 讀值每一格的大小；0 表示沒有限制 |
| `origin` | 基準值 | 0 | 倍率誤差與解析度由此值起算 |
| `limit` | 範圍 | `none` | `none` 沒有限制、`both` 上下限都有、`upper` 只有上限、`lower` 只有下限 |
| `lower` | 下限 | 0 | 範圍包含下限時使用 |
| `upper` | 上限 | 1 | 範圍包含上限時使用 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

預設值等於只有取樣、沒有誤差的感測器，不是特定產品的規格。誤差的大小須由資料手冊或量測取得，也**沒有和實體比對**。

### 計算方式

每次取樣依序計算，兩次取樣之間保持不變：

1. **延遲**：取得 `t − delay` 時的真實值 `x`。開始後還不到延遲的時間時，使用第一次取樣的值，相當於開始之前一直沒有改變。
2. **倍率誤差與偏移**：`x + gain_error × (x − origin) + bias`
3. **雜訊**：加上平均 0 的常態分布亂數。
4. **範圍**：超出上下限時停在上下限。設定範圍時多一個布林輸出 `outside`（超出範圍），表示這時的讀值不能使用。
5. **解析度**：四捨五入到最近的一格，各格是 `origin + 整數 × resolution`。讀值只會是範圍以內的格子，因此上下限不在格子上時，讀值到不了上下限。

### 使用時注意

- **溫度感測器的基準值填 `0 degC`。** 訊號以 K 計算，基準值是 0 時由絕對零度起算：25 °C 的 1% 會變成 2.98 °C 而不是 0.25 °C，每 0.5 °C 一格的讀值也不會落在整數上。偏移、標準差與解析度是溫差，單位寫 `delta_degC`。
- **倍率誤差**：資料手冊寫「滿刻度的 ±1%」時不是倍率誤差，而是固定的大小，改填在偏移。寫「讀值的 ±1%」時才填在這裡。±1% 是範圍，實際的誤差可能是其中任何一個值，須分別嘗試上下限。
- **類比轉數位**：10 位元、0 到 5 V 時，解析度是 `5/1024` V，上限是 `1023 × 5/1024 = 4.99512` V。這裡是四捨五入；多數的轉換器是無條件捨去，要表示這種情形時，偏移再減少半格，讀值就會相同，但輸入在最低的半格時會被標示為超出範圍。
- **反應較慢的感測器**（例如有外殼的溫度感測器）須在前面接[轉移函數](continuous.md#轉移函數-transfer_function)，例如 `1 / (5 s + 1)`；它由 0 開始，溫度會由 0 K 開始，因此溫度感測器改用[熱阻與熱容](thermal.md)並設定初始溫度；這裡的延遲只是晚一點得到相同的數值。
- **回授**：讀值在取樣的當下就使用輸入，有延遲時也一樣（開始時需要第一筆的值）。受控體有直接饋通時會形成代數迴路，例如以加速度回授到力，這時加入[單位延遲](discrete.md#單位延遲-unit_delay)。
- **定步長**時，取樣週期與偏移必須是步長的整數倍。
- **線性化**：雜訊、偏移與基準值不影響結果。有解析度時讀值一格一格改變，斜率是 0，線性化之前先把解析度改為 0。它是取樣的模組，不能和連續的受控體合成一個線性系統；設計控制器時，把輸入與輸出選在受控體的兩端。
- 沒有包含非線性、遲滯、溫度造成的漂移、隨時間緩慢改變的偏移，以及 1/f 雜訊。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體的一部分，不是控制器。

執行中可以調整倍率誤差、偏移、標準差、雜訊密度、解析度、基準值與上下限，下一次取樣時生效。

**單位的檢查**：真實值、使用到的上下限與基準值的單位必須相同；偏移、雜訊與解析度是差值，真實值是溫度時必須是溫差。上下限以 °C 填寫，而使用到的基準值只填數字時會提示。

## 例子

溫度由 20 °C 開始每秒上升 1 °C。感測器每秒取樣一次，延遲 2 s，多 2%，每 0.5 °C 一格，最高 30 °C。例如 5 s 時的讀值來自 3 s 的 23 °C：`23 × 1.02 = 23.46`，最近的一格是 23.5 °C。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
true = model.add(
    "labcontrol.sources.ramp",
    "溫度",
    {"slope": Quantity(1, "delta_degC/s"), "initial_value": Quantity(20, "degC")},
)
sensor = model.add(
    "labcontrol.sensors.characteristics",
    "溫度感測器",
    {
        "gain_error": Quantity(2, "%"),
        "delay": 2,
        "resolution": Quantity(0.5, "delta_degC"),
        "origin": Quantity(0, "degC"),
        "limit": "upper",
        "upper": Quantity(30, "degC"),
        "period": 1,
    },
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((true, "y"), (sensor, "u"))
model.connect((true, "y"), (scope, "u1"))
model.connect((sensor, "y"), (scope, "u2"))
model.connect((sensor, "outside"), (scope, "u3"))

with Simulation(compile_model(model), step="1") as simulation:
    simulation.run("15")
record = simulation.result["紀錄"]
actual, reading, outside = (s.values for s in record.series)
for k in (0, 2, 5, 10, 15):
    note = "，超出範圍" if outside[k] else ""
    print(f"{k:2d} s：實際 {actual[k] - 273.15:.1f} °C，讀值 {reading[k] - 273.15:.1f} °C{note}")
```

輸出：

```text
 0 s：實際 20.0 °C，讀值 20.5 °C
 2 s：實際 22.0 °C，讀值 20.5 °C
 5 s：實際 25.0 °C，讀值 23.5 °C
10 s：實際 30.0 °C，讀值 28.5 °C
15 s：實際 35.0 °C，讀值 30.0 °C，超出範圍
```
