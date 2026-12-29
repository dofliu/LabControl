# 非線性模組

類型代號都以 `labcontrol.nonlinear.` 開頭。輸入埠是 `u`，輸出埠是 `y`。

## 共同規則

- **維度**：可接純量、向量與矩陣，逐元素計算，輸出與輸入同維度。參數都是純量，套用到所有元素；各元素的上下限不同時，先用[分解](logic.md#分解-split)拆開。
- **取樣時間**：跟隨輸入。輸入是離散訊號時，只在取樣時刻計算。
- **單位**：上下限、死區與門檻的單位須和輸入相同，參數寫明單位時會檢查。飽和與死區的輸出和輸入相同，遲滯的輸出由高低位決定。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。上下限、門檻與輸出值可以用 °C 輸入（溫度）或 `delta_degC`（溫差）。
- **求解器**：變步長求解會停在轉折或切換的時刻。定步長求解器不會另外停下，轉折附近的準確度較差。
- **NaN**：飽和與死區照樣輸出 NaN；遲滯保持原本的位置。

## 飽和 `saturation`

輸入在上下限以內時 `y = u`，超出時停在上限或下限。用來表示致動器的極限，例如馬達驅動器的最大電壓。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `limit` | 限制 | `both` | `both` 上下限都有、`upper` 只有上限、`lower` 只有下限 |
| `lower` | 下限 | -1 | `limit` 是 `upper` 時不使用 |
| `upper` | 上限 | 1 | `limit` 是 `lower` 時不使用 |

- 下限不可大於上限；兩者相等時輸出固定。
- 輸入是無限大時，輸出停在上下限，因此上游的除以零不會使模擬停止。
- 只限制輸出，不會停止上游的累積。要限制積分的結果時，使用[積分](continuous.md#積分-integrator)自己的上下限。

執行中可以調整上下限，不能更換 `limit`。

## 死區 `dead_zone`

輸入在死區內時 `y = 0`；高於上限時 `y = u - upper`，低於下限時 `y = u - lower`。輸出在邊界是連續的，不會跳變。用來表示間隙中的彈簧，或閥門與馬達的起動死區。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `lower` | 死區下限 | -0.5 | 不可大於上限 |
| `upper` | 死區上限 | 0.5 | |

執行中可以調整兩個參數。

## 遲滯 `hysteresis`

有兩個門檻的開關。輸入升到上門檻（含）時切到高位，降到下門檻（含）時切回低位，在兩者之間保持不變。用於溫度開關、液位控制，以及避免雜訊造成的來回切換。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `lower` | 下門檻 | -0.5 | 必須小於上門檻 |
| `upper` | 上門檻 | 0.5 | |
| `low_output` | 低位輸出 | 0 | |
| `high_output` | 高位輸出 | 1 | |
| `initial` | 初始位置 | `low` | `low` 低位、`high` 高位；開始時輸入在兩個門檻之間才使用 |

- 需要相反的動作時，把兩個輸出值對調。例如加熱器在溫度低時開啟：低位輸出填 1，高位輸出填 0。
- 輸出是數值。需要布林時，再接[比較](logic.md#比較-compare)。
- 接在連續訊號後面時，位置只在主要時間步切換。到達門檻的那一筆紀錄仍是切換前的值，下一筆才是新的值；積分從到達門檻的時刻起就使用新的值。
- 接在離散訊號後面時，在到達門檻的取樣時刻立即切換。
- 定步長求解器最多晚一個步長才切換，輸入會略微超出門檻。
- 輸入與輸出視為在同一時刻互相影響，因此不能打斷代數迴路。

執行中可以調整初始位置以外的參數。接在連續訊號後面時，新的門檻從下一個主要時間步開始生效。

## 例子

溫度開關：環境 20 °C，溫度降到 48 °C 時開始加熱，升到 52 °C 時停止。加熱時每秒升溫 0.5 °C，散熱速率是 0.01 ×（溫度 − 環境溫度）。這裡以「比環境高幾度」計算，因此門檻是 28 與 32。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
heater = model.add(
    "labcontrol.nonlinear.hysteresis",
    "加熱器",
    {"lower": 28, "upper": 32, "low_output": 0.5, "high_output": 0},
)
loss = model.add("labcontrol.math.gain", "散熱", {"gain": 0.01})
rate = model.add("labcontrol.math.sum", "溫度變化", {"signs": "+-"})
rise = model.add("labcontrol.continuous.integrator", "溫升")
for source, target in [
    (rise, (heater, "u")),
    (rise, (loss, "u")),
    (heater, (rate, "u1")),
    (loss, (rate, "u2")),
    (rate, (rise, "u")),
]:
    model.connect((source, "y"), target)

plan = compile_model(model)
where = {signal.ref.block_id: i for i, signal in enumerate(plan.signals)}


def show(simulation):
    if simulation.time % 10:  # 不是 10 秒的倍數，就是停在門檻的時刻
        print(f"{simulation.time:.2f} s：{20 + simulation.signals[where[rise]]:.2f} °C")


with Simulation(plan, step=10, solver="dop853") as simulation:
    simulation.run(150, show)
```

輸出：

```text
102.17 s：52.00 °C
115.52 s：48.00 °C
135.59 s：52.00 °C
148.94 s：48.00 °C
```
