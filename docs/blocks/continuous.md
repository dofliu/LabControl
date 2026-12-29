# 連續動態模組

類型代號都以 `labcontrol.continuous.` 開頭。輸入埠是 `u`，輸出埠是 `y`。

## 共同規則

- **取樣時間**：一律連續執行。輸入是離散訊號時，在兩次取樣之間視為保持不變。
- **單位**：積分的輸出是輸入的單位乘上秒，並須和初始值及使用中的上下限相同；初始值寫明單位（例如 `0 V`）時，輸入的單位不知道也能推導。轉移函數與狀態空間的係數沒有記錄單位，因此不推導輸出，請自行確認。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。初始值與上下限可以用 °C 輸入（溫度）或 `delta_degC`（溫差）。
- **求解器**：定步長求解器的步長，應明顯小於系統最快的時間常數，否則結果會不準確或發散。同時有很快與很慢的變化時，改用變步長的 `radau`。
- **發散**：狀態變成無限大或 NaN 時模擬會停止，並指出模組與時刻。

## 積分 `integrator`

`y = 初始值 + ∫ u dt`，由時刻 0 開始。可接純量、向量與矩陣，逐元素積分。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `initial_value` | 初始值 | 0 | 純量、向量或矩陣；填純量時套用到所有元素 |
| `limit` | 限制 | `none` | `none` 沒有限制、`upper` 只有上限、`lower` 只有下限、`both` 上下限都有 |
| `lower` | 下限 | -1 | 限制是 `lower` 或 `both` 時使用，套用到所有元素 |
| `upper` | 上限 | 1 | 限制是 `upper` 或 `both` 時使用，套用到所有元素 |

- 到達上下限後停止積分；輸入反向時立刻離開，不必先抵消超過的部分。輸出不會超過上下限。
- 變步長求解時，會停在到達與離開上下限的時刻。定步長求解時，到達後沒有誤差，離開時的誤差約與步長的平方成正比。
- 上下限只限制輸出，不會讓上游的訊號變成 0。例如以兩個積分組成位置與速度時，位置停在上限，速度仍會繼續變化。
- 向量訊號的回授迴路，請把初始值填成向量，才能決定迴路的維度。
- 初始值必須在上下限以內，否則不能開始模擬。

執行中可以調整上下限。目前的值超出新的範圍時，輸出立刻拉回範圍內。

## 轉移函數 `transfer_function`

`Y(s) = 分子(s) / 分母(s) × U(s)`，單輸入單輸出，初始狀態為 0。需要設定初始狀態時，改用狀態空間。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `numerator` | 分子 | `[1]` | 係數由最高次排到常數項 |
| `denominator` | 分母 | `[1, 1]` | 同上；`[1, 0.4, 4]` 代表 s² + 0.4 s + 4 |

- 分子的次數不可高於分母，否則需要輸入的微分，無法實現。需要微分時加上濾波，例如 `s / (0.01 s + 1)`。
- 分子與分母次數相同時，輸入在同一時刻就影響輸出；接成回授可能形成代數迴路。
- 前面多餘的 0 會自動忽略。
- 高階多項式的係數有微小誤差，極點就可能明顯改變。建議拆成多個一階與二階的轉移函數串接。

執行中可以調整係數，輸出會保持連續，但不能改變分母的次數，也不能改變輸入是否直接影響輸出。

## 狀態空間 `state_space`

`x' = A x + B u`，`y = C x + D u`。可有多個輸入與輸出。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `a` | A | `[[-1]]` | n × n，n 是狀態個數 |
| `b` | B | `[[1]]` | n × 輸入個數；填一維陣列代表只有一個輸入 |
| `c` | C | `[[1]]` | 輸出個數 × n；填一維陣列代表只有一個輸出 |
| `d` | D | 0 | 輸出個數 × 輸入個數；填 0 代表全部是 0 |
| `initial_state` | 初始狀態 | 0 | 長度 n 的向量；填純量時套用到所有狀態 |

- 只有一個輸入時，輸入埠是純量，否則是向量；輸出相同。多個純量訊號先用合併模組接成向量。
- D 不全為 0 時，輸入在同一時刻就影響輸出，接成回授可能形成代數迴路。
- 要觀察所有狀態時，把 C 設為單位矩陣。
- 變步長的絕對容許誤差直接套用在每個狀態。狀態的數值很小時（例如微安培）須縮小絕對誤差。

執行中可以調整 A、B、C、D，狀態保持不變，但不能改變矩陣的大小，也不能讓 D 在全為 0 與不全為 0 之間改變。

## 例子

質量 1 kg、阻尼 1 N·s/m、彈簧 4 N/m，由時刻 0 起施加 4 N 的力。一邊用兩個積分組成 `a = 4 - v - 4 x`，另一邊用轉移函數 `1 / (s² + s + 4)`，兩者的位移相同。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
force = model.add("labcontrol.sources.constant", "力", {"value": 4})
acceleration = model.add("labcontrol.math.sum", "加速度", {"signs": "+--"})
velocity = model.add("labcontrol.continuous.integrator", "速度")
position = model.add("labcontrol.continuous.integrator", "位移")
spring = model.add("labcontrol.math.gain", "彈簧", {"gain": 4})
system = model.add(
    "labcontrol.continuous.transfer_function", "轉移函數", {"denominator": [1, 1, 4]}
)
for source, target in [
    (force, (acceleration, "u1")),
    (velocity, (acceleration, "u2")),
    (spring, (acceleration, "u3")),
    (acceleration, (velocity, "u")),
    (velocity, (position, "u")),
    (position, (spring, "u")),
    (force, (system, "u")),
]:
    model.connect((source, "y"), target)

plan = compile_model(model)
where = {signal.ref.block_id: i for i, signal in enumerate(plan.signals)}


def show(simulation):
    x, y = (simulation.signals[where[block]] for block in (position, system))
    if simulation.time % 1 == 0:
        print(f"{simulation.time:g} s：{x:.4f} m、{y:.4f} m")


with Simulation(plan, step=0.01) as simulation:
    simulation.run(5, show)
```

輸出：

```text
0 s：0.0000 m、0.0000 m
1 s：1.0706 m、1.0706 m
2 s：1.3372 m、1.3372 m
3 s：0.8277 m、0.8277 m
4 s：0.9507 m、0.9507 m
5 s：1.0848 m、1.0848 m
```
