# 輸出電壓或電流的感測器

類型代號以 `labcontrol.sensors.` 開頭，在模組面板的「感測與致動」。壓力、流量、溫度與荷重感測器輸出電壓或電流，經過類比輸入讀取後，再換算回物理量。

| 感測器 | 感測 | 換算 |
|---|---|---|
| 壓力、流量、位移，以及輸出 0–5 V、4–20 mA 等的溫度傳送器 | [線性傳送器](#線性傳送器-transmitter) | [類比換算](#類比換算-analog_scaling) |
| 荷重元與其他應變規電橋 | [荷重元](#荷重元-load_cell) | 類比換算，以兩點校正 |
| 熱敏電阻、Pt100、Pt1000 | [電阻溫度計](#電阻溫度計-resistance_thermometer) | [測溫換算](#測溫換算-thermometer_reading) |

預設值不是特定產品的規格，也**沒有和實體比對**。這裡只計算理想的關係；倍率誤差、偏移、雜訊、延遲與解析度在感測器和換算之間接上[感測器特性](sensors.md)。

## 接到類比輸入

`物理量 → 感測器 → 感測器特性（選用） → 類比輸入 → 換算 → 控制器`

[類比輸入](hardware.md#類比輸入-analog_input)的 `u` 接感測器的電壓，就是它的模擬值。連接裝置後改用實際的讀值，換算與控制器都不必修改。

- **電流輸出**：類比輸入只能讀電壓，中間以電阻換成電壓。加入[增益](math.md#增益-gain)並填入電阻，例如 `250 ohm`，4–20 mA 就是 1–5 V；換算時「訊號」選電壓，填入換成的電壓。3.3 V 的控制板要用較小的電阻，例如 150 Ω 是 0.6–3 V。
- **控制板的輸入範圍**：類比輸入超出範圍時，模擬值只停在上下限，**實體則可能損壞控制板**。接線前須由人員確認感測器的最高輸出，包含故障時的輸出。
- **感測器的反應時間**：溫度感測器以[熱阻與熱容](thermal.md)表示，初始溫度可以設定；其他感測器在傳送器之後接[轉移函數](continuous.md#轉移函數-transfer_function)，它由 0 開始。

## 線性傳送器 `transmitter`

輸入 `u` 是物理量，輸出 `y` 是電壓（V）或電流（A），都是純量。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `low` | 量程起點 | 0 | 對應到訊號起點的物理量，例如 `0 bar`、`-50 degC` |
| `high` | 量程終點 | 1 | 對應到訊號終點的物理量 |
| `signal` | 訊號 | `voltage` | `voltage` 電壓、`current` 電流 |
| `voltage_low` | 電壓起點 | 0 V | 訊號是電壓時使用 |
| `voltage_high` | 電壓終點 | 5 V | 訊號是電壓時使用 |
| `current_low` | 電流起點 | 4 mA | 訊號是電流時使用 |
| `current_high` | 電流終點 | 20 mA | 訊號是電流時使用 |
| `under` | 起點以外的餘裕 | 0 | 輸出可以低於起點多少，以量程的比例表示，0 到 1 |
| `over` | 終點以外的餘裕 | 0 | 輸出可以超過終點多少，以量程的比例表示，0 到 1 |

- `比例 = (u − 量程起點) / (量程終點 − 量程起點)`，限制在 `−under` 到 `1 + over`
- `y = 訊號起點 + 比例 × (訊號終點 − 訊號起點)`

例如 4–20 mA 的傳送器最低輸出 3.8 mA、最高 20.5 mA 時，`under` 是 `1.25 %`，`over` 是 `3.125 %`。終點可以小於起點，表示反向的輸出。

**單位**：量程的起點、終點與輸入必須相同。溫度的兩端都要寫單位，只填 0 會視為 0 K。壓力須分清楚絕對壓力與錶壓力：[氣壓元件](pneumatic.md)使用絕對壓力，量程 0–10 bar 的錶壓力感測器要先減去大氣壓力。

## 類比換算 `analog_scaling`

線性傳送器的反函數。輸入 `u` 是電壓或電流，輸出 `y` 是物理量，`outside` 是布林，表示訊號超出範圍。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `low` | 量程起點 | 0 | 對應到訊號起點的物理量 |
| `high` | 量程終點 | 1 | 對應到訊號終點的物理量 |
| `signal` | 訊號 | `voltage` | `voltage` 電壓、`current` 電流 |
| `voltage_low` | 電壓起點 | 0 V | 訊號是電壓時使用 |
| `voltage_high` | 電壓終點 | 5 V | 訊號是電壓時使用 |
| `current_low` | 電流起點 | 4 mA | 訊號是電流時使用 |
| `current_high` | 電流終點 | 20 mA | 訊號是電流時使用 |
| `under` | 起點以外的餘裕 | 0 | 換算後的數值可以低於起點多少，以量程的比例表示，0 到 1 |
| `over` | 終點以外的餘裕 | 0 | 換算後的數值可以超過終點多少，以量程的比例表示，0 到 1 |

- **超出範圍**：訊號超過餘裕時，`y` 停在上下限，`outside` 為真。剛好停在上下限時不算超出；為了避免捨入誤差，判斷時容許量程的百萬分之一。
- **斷線**：4–20 mA 斷線時是 0 mA，`outside` 一定為真（`under` 小於 0.25 時）。0–5 V 的感測器斷線後可能剛好讀到 0 V，無法和起點分辨。
- **感測器飽和**：要察覺傳送器已經停在上限，這裡的餘裕須小於傳送器的餘裕。兩邊填得相同時，飽和的訊號不算超出。
- **控制器必須處理 `outside`**，例如以[切換開關](logic.md)改用安全的命令；`y` 在超出範圍時看起來仍是正常的數值。
- 可以[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)。

## 荷重元 `load_cell`

應變規組成的電橋，輸出和激勵電壓成正比，再經過放大器。輸入 `f` 是力（N），輸出 `v` 是放大後的電壓（V）。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `capacity` | 額定荷重 | 50 N | 可以輸入 `5 kgf`；kg 是質量，不能使用 |
| `sensitivity` | 靈敏度 | 0.002 | 額定荷重時電橋的輸出除以激勵電壓，寫成 `2 mV/V`；受力方向相反時填負值 |
| `zero` | 零點輸出 | 0 | 沒有受力時電橋的輸出除以激勵電壓，例如 `0.02 mV/V` |
| `excitation` | 激勵電壓 | 5 V | 供應電橋的電壓 |
| `gain` | 放大倍率 | 400 | 填 1 表示直接輸出電橋的電壓 |
| `reference` | 參考電壓 | 0 V | 電橋輸出是 0 時，放大器的輸出；須量測兩個方向的力時使用 |
| `lower` | 輸出下限 | 0 V | 放大器能輸出的最低電壓 |
| `upper` | 輸出上限 | 5 V | 放大器能輸出的最高電壓 |

- `電橋的電壓 = 激勵電壓 × (零點輸出 + 靈敏度 × f / 額定荷重)`
- `v = 參考電壓 + 放大倍率 × 電橋的電壓`，停在輸出上下限

例如 2 mV/V、5 V 時，滿載只有 10 mV，放大 400 倍是 4 V。`lower` 是 0 而參考電壓也是 0 時，反方向的力讀不到。

**換算**使用「類比換算」，以兩點校正：`voltage_low` 填沒有受力時的電壓，`voltage_high` 填已知重量 `high` 的電壓，零點輸出與放大倍率的誤差就一併包含。

超過額定荷重時仍以直線計算，只受放大器限制；實體可能永久變形。沒有包含非線性、潛變與溫度的影響，也沒有模擬直接輸出數位值的放大器（例如以時脈讀取的轉換晶片）。

## 電阻溫度計 `resistance_thermometer`

熱敏電阻或白金電阻和一個固定電阻串聯，輸出中間的電壓。輸入 `t` 是溫度（K），輸出 `v` 是電壓（V）、`r` 是感測器的電阻（Ω）。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `element` | 元件 | `beta` | `beta` 熱敏電阻以 B 值表示、`steinhart` 熱敏電阻以 A、B、C 係數表示、`platinum` 白金電阻 |
| `resistance` | 標稱電阻 | 10 kΩ | 熱敏電阻是參考溫度時的電阻，白金電阻是 0 °C 時的電阻（Pt100 填 `100 ohm`）；以係數表示時不使用 |
| `reference_temperature` | 參考溫度 | 298.15 K | 以 B 值表示時使用，通常是 `25 degC` |
| `beta` | B 值 | 3950 K | 以 B 值表示時使用 |
| `a` | 係數 A | 1.129148e-3 1/K | 以係數表示時使用，電阻以 Ω 計算 |
| `b` | 係數 B | 2.34125e-4 1/K | 同上，必須大於 0 |
| `c` | 係數 C | 8.76741e-8 1/K | 同上，0 以上 |
| `series` | 分壓電阻 | 10 kΩ | 和感測器串聯的固定電阻 |
| `supply` | 分壓的電源電壓 | 5 V | |
| `position` | 感測器的位置 | `ground` | `ground` 接地的一側、`supply` 接電源的一側 |
| `lower` | 溫度下限 | 233.15 K | 可以使用的最低溫度（−40 °C），超出時停在下限 |
| `upper` | 溫度上限 | 398.15 K | 可以使用的最高溫度（125 °C），超出時停在上限 |

### 公式與使用時注意

| 元件 | 公式，溫度 `T` 以 K、`θ` 以 °C 計算 |
|---|---|
| `beta` | `r = 標稱電阻 × exp(B × (1/T − 1/參考溫度))` |
| `steinhart` | `1/T = A + B ln r + C (ln r)³` |
| `platinum` | `r = 標稱電阻 × (1 + 3.9083e-3 θ − 5.775e-7 θ²)`；0 °C 以下另加 `−4.183e-12 (θ − 100) θ³`（IEC 60751），範圍是 −200 到 850 °C |

- 接地的一側：`v = 電源電壓 × r / (r + 分壓電阻)`；接電源的一側：`v = 電源電壓 × 分壓電阻 / (r + 分壓電阻)`。
- **分壓電阻**接近常用溫度時的電阻，電壓的變化最大。
- **白金電阻**直接分壓時電壓的變化很小：Pt100 接 1 kΩ 與 3.3 V，每 °C 不到 1.2 mV，而 10 位元、5 V 的類比輸入每格是 4.9 mV。實際多使用專用的轉換電路，可以改用線性傳送器表示。
- **B 值只在兩個溫度之間準確**，範圍大時改用係數。預設的係數是常見的 10 kΩ 熱敏電阻的例子，實際的數值須查資料手冊。
- **自體發熱**：感測器消耗 `v_r² / r` 的功率（`v_r` 是感測器兩端的電壓），溫度會高於被測物。這裡沒有包含，可以由資料手冊的散熱常數估計：功率除以散熱常數就是多出的溫度。
- 沒有包含導線的電阻。Pt100 每 0.39 Ω 就是 1 °C，兩線接法的影響很大。

## 測溫換算 `thermometer_reading`

電阻溫度計的反函數。輸入 `v` 是電壓（V），輸出 `t` 是溫度（K），`outside` 是布林，表示電壓超出溫度上下限對應的範圍。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `element` | 元件 | `beta` | 以下參數的意義都和電阻溫度計相同 |
| `resistance` | 標稱電阻 | 10 kΩ | |
| `reference_temperature` | 參考溫度 | 298.15 K | |
| `beta` | B 值 | 3950 K | |
| `a` | 係數 A | 1.129148e-3 1/K | |
| `b` | 係數 B | 2.34125e-4 1/K | |
| `c` | 係數 C | 8.76741e-8 1/K | |
| `series` | 分壓電阻 | 10 kΩ | |
| `supply` | 分壓的電源電壓 | 5 V | |
| `position` | 感測器的位置 | `ground` | |
| `lower` | 溫度下限 | 233.15 K | 超出時停在下限 |
| `upper` | 溫度上限 | 398.15 K | 超出時停在上限 |

- **斷線與短路**：電壓會是 0 或電源電壓，`outside` 為真，`t` 停在其中一端。熱敏電阻接地時，斷線看起來是最低溫，**加熱的控制器會一直加熱**，因此必須處理 `outside`。
- 兩個模組的參數須由使用者填得相同，不同時不會提示；可以刻意填得不同，檢查電阻或 B 值的誤差造成的影響。
- 不能轉成控制板的程式。

執行中可以調整五個模組的全部數值參數，不能改變元件、感測器的位置與訊號的種類。輸入是 NaN 時，輸出也是 NaN，`outside` 是假。

## 例子

第一個例子是 0–10 bar、4–20 mA 的壓力傳送器，經過 250 Ω 接到類比輸入。壓力每秒上升 2.5 bar，超過 10 bar 後讀值停在 10 bar。傳送器有餘裕，換算沒有，因此能察覺超出。第二個例子由熱敏電阻的電壓換算溫度，最後一筆是斷線。

```python
import numpy as np

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

library = load_library()
model = Model(library)
span = {"low": Quantity(0, "bar"), "high": Quantity(10, "bar")}
pressure = model.add("labcontrol.sources.ramp", "壓力", {"slope": Quantity(2.5, "bar/s")})
sensor = model.add(
    "labcontrol.sensors.transmitter",
    "壓力傳送器",
    {**span, "signal": "current", "over": Quantity(3.125, "%")},
)
load = model.add("labcontrol.math.gain", "電阻", {"gain": Quantity(250, "ohm")})
board = model.add("labcontrol.hardware.analog_input", "類比輸入", {"maximum": 5.5})
scaling = model.add("labcontrol.sensors.analog_scaling", "換算", {**span, "voltage_low": 1})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 4})
for source, target in [
    ((pressure, "y"), (sensor, "u")),
    ((sensor, "y"), (load, "u")),
    ((load, "y"), (board, "u")),
    ((board, "y"), (scaling, "u")),
    ((pressure, "y"), (scope, "u1")),
    ((board, "y"), (scope, "u2")),
    ((scaling, "y"), (scope, "u3")),
    ((scaling, "outside"), (scope, "u4")),
]:
    model.connect(source, target)

with Simulation(compile_model(model), step="0.1") as simulation:
    simulation.run(5)
actual, volt, reading, outside = (s.values for s in simulation.result["紀錄"].series)
for k in (0, 10, 30, 50):
    note = "，超出範圍" if outside[k] else ""
    print(
        f"{actual[k] / 1e5:4.1f} bar：{volt[k]:.3f} V，讀值 {reading[k] / 1e5:.1f} bar{note}"
    )

# 單獨計算一個模組
thermistor = library.get("labcontrol.sensors.resistance_thermometer")("熱敏電阻")
convert = library.get("labcontrol.sensors.thermometer_reading")("換算")
none = np.empty(0)
volts = [thermistor.outputs(0, (c + 273.15,), none, none)[0] for c in (0, 25, 60)]
for v in (*volts, 5.0):
    kelvin, outside = convert.outputs(0, (v,), none, none)
    print(f"{v:.3f} V：{kelvin - 273.15:.1f} °C" + ("，超出範圍" if outside else ""))
```

輸出：

```text
 0.0 bar：1.000 V，讀值 0.0 bar
 2.5 bar：2.000 V，讀值 2.5 bar
 7.5 bar：4.000 V，讀值 7.5 bar
12.5 bar：5.125 V，讀值 10.0 bar，超出範圍
3.854 V：0.0 °C
2.500 V：25.0 °C
0.996 V：60.0 °C
5.000 V：-40.0 °C，超出範圍
```
