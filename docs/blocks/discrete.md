# 離散動態模組

類型代號都以 `labcontrol.discrete.` 開頭。輸入埠是 `u`，輸出埠是 `y`。

## 共同規則

- **取樣時刻**：偏移、偏移 + 週期、偏移 + 2 × 週期……，只在這些時刻計算，兩次取樣之間輸出保持不變。
- **步長**：取樣週期與偏移都必須是模擬步長的整數倍，否則不能開始模擬，錯誤訊息會建議可用的步長。
- **偏移**：偏移不為 0 時，第一次取樣之前，單位延遲輸出初始值，零階保持輸出時刻 0 的輸入，離散轉移函數以狀態 0 計算，離散狀態空間以初始狀態計算。
- **單位**：單位延遲與零階保持的輸出和輸入相同，單位延遲的初始值也須相同。離散轉移函數與離散狀態空間的係數沒有記錄單位，因此不推導輸出，請自行確認。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。單位延遲的初始值可以用 °C 輸入（溫度）或 `delta_degC`（溫差）。
- **發散**：狀態變成無限大或 NaN 時模擬會停止，並指出模組與時刻。
- 取樣週期與偏移不能在執行中調整。

## 單位延遲 `unit_delay`

`y[k] = u[k-1]`，`y[0] = 初始值`。可接純量、向量與矩陣。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `initial_value` | 初始值 | 0 | 純量、向量或矩陣；填純量時套用到所有元素。布林訊號以 0 代表假、1 代表真 |
| `kind` | 訊號型別 | `number` | `number` 數值、`boolean` 布林 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 放在回授迴路中可以消除代數迴路，代價是多一個取樣週期的延遲。
- 向量訊號的回授迴路，請把初始值填成向量，才能決定迴路的維度。
- 不同取樣週期的訊號相接時，取到的是取樣時刻當下的值。

## 零階保持 `zero_order_hold`

在取樣時刻 `y = u`，並保持到下一個取樣時刻。沒有延遲。可接純量、向量與矩陣，可用來模擬類比輸入的取樣，或把快的訊號轉成慢的取樣週期。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `kind` | 訊號型別 | `number` | `number` 數值、`boolean` 布林 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 輸入在同一時刻就影響輸出，因此不能消除代數迴路；需要時改用單位延遲。
- 輸入剛好在取樣時刻跳變時，步階、方波等訊號源取到的是跳變後的值。
- 沒有抗混疊濾波：輸入的頻率高於取樣頻率的一半時，取樣結果會出現不存在的低頻訊號。

## 離散轉移函數 `transfer_function`

`Y(z) = 分子(z) / 分母(z) × U(z)`，單輸入單輸出，初始狀態為 0。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `numerator` | 分子 | `[1]` | z 的係數，由最高次排到常數項 |
| `denominator` | 分母 | `[1, -0.5]` | 同上；`[1, -0.5]` 代表 z - 0.5 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 預設值代表 `1 / (z - 0.5)`，也就是 `y[k] = 0.5 y[k-1] + u[k-1]`。
- 係數以 z⁻¹ 表示時，先把分子與分母同乘 z 的次方。例如 `0.2 / (1 - 0.8 z⁻¹)` 等於 `0.2 z / (z - 0.8)`，分子填 `[0.2, 0]`，分母填 `[1, -0.8]`。分子只填 `[0.2]` 會多延遲一次。
- 分子的次數不可高於分母，否則需要未來的輸入，無法實現。
- 分子與分母次數相同時，輸入在同一時刻就影響輸出；接成回授可能形成代數迴路。
- 係數隨取樣週期而定。改變取樣週期時，必須重新計算係數。
- 高階系統建議拆成多個一階與二階的轉移函數串接，減少捨入誤差的影響。

執行中可以調整係數，目前的狀態保持不變，由下一個取樣時刻開始用新的係數更新；但不能改變分母的次數，也不能改變輸入是否直接影響輸出。

## 離散狀態空間 `state_space`

`x[k+1] = A x[k] + B u[k]`，`y[k] = C x[k] + D u[k]`。可有多個輸入與輸出。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `a` | A | `[[0.5]]` | n × n，n 是狀態個數 |
| `b` | B | `[[1]]` | n × 輸入個數；填一維陣列代表只有一個輸入 |
| `c` | C | `[[1]]` | 輸出個數 × n；填一維陣列代表只有一個輸出 |
| `d` | D | 0 | 輸出個數 × 輸入個數；填 0 代表全部是 0 |
| `initial_state` | 初始狀態 | 0 | 長度 n 的向量；填純量時套用到所有狀態 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 只有一個輸入時，輸入埠是純量，否則是向量；輸出相同。多個純量訊號先用合併模組接成向量。
- D 不全為 0 時，輸入在同一時刻就影響輸出，接成回授可能形成代數迴路。
- 矩陣隨取樣週期而定。連續系統的矩陣須先[離散化](../USER_GUIDE.md#離散化)，不可直接填入。
- **控制板**：可以[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)（尚未實機驗證）；單精度的誤差太大時會拒絕。
- 以 Python 使用時，`labcontrol.blocks.linear` 的 `add_system(模型, 線性系統, 名稱)` 可以直接加入設計或離散化的結果；連續系統會使用連續的[狀態空間](continuous.md#狀態空間-state_space)。

執行中可以調整 A、B、C、D，狀態保持不變，但不能改變矩陣的大小，也不能讓 D 在全為 0 與不全為 0 之間改變。

## 例子

每 0.5 s 取樣一次的比例控制器，控制時間常數 1 s 的連續系統：`u = 2 × (1 - y)`。穩態誤差是 `1 / (1 + 2)`，因此 y 會趨近 0.6667；取樣較慢，所以途中有超越量。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
target = model.add("labcontrol.sources.constant", "目標", {"value": 1})
error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
sampler = model.add("labcontrol.discrete.zero_order_hold", "取樣", {"period": 0.5})
gain = model.add("labcontrol.math.gain", "比例", {"gain": 2})
plant = model.add("labcontrol.continuous.transfer_function", "受控體")
for source, target_port in [
    (target, (error, "u1")),
    (plant, (error, "u2")),
    (error, (sampler, "u")),
    (sampler, (gain, "u")),
    (gain, (plant, "u")),
]:
    model.connect((source, "y"), target_port)

plan = compile_model(model)
where = {signal.ref.block_id: i for i, signal in enumerate(plan.signals)}


def show(simulation):
    u, y = (simulation.signals[where[block]] for block in (gain, plant))
    if simulation.time % 0.5 == 0:
        print(f"{simulation.time:.1f} s：控制量 {u:.4f}、輸出 {y:.4f}")


with Simulation(plan, step=0.01) as simulation:
    simulation.run(3, show)
```

輸出：

```text
0.0 s：控制量 2.0000、輸出 0.0000
0.5 s：控制量 0.4261、輸出 0.7869
1.0 s：控制量 0.7101、輸出 0.6450
1.5 s：控制量 0.6588、輸出 0.6706
2.0 s：控制量 0.6681、輸出 0.6660
2.5 s：控制量 0.6664、輸出 0.6668
3.0 s：控制量 0.6667、輸出 0.6666
```
