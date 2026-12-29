# 邏輯與路由模組

類型代號都以 `labcontrol.logic.` 開頭。多個輸入的埠依序是 `u1`、`u2`…。

## 共同規則

- **型別**：布林與數值不會自動互換。數值換成布林用比較；布林換成數值用切換開關，兩個輸入分別接常數 1 與 0。
- **維度**：比較、邏輯與切換開關逐元素計算，可接純量、向量與矩陣；純量可與任何維度一起計算，兩個不是純量的輸入維度必須相同。
- **取樣時間**：跟隨輸入。輸入都是離散訊號時，只在取樣時刻計算。
- **單位**：比較的兩個輸入、切換開關的兩個輸入須相同。合併可以放不同單位的訊號，此時輸出的單位不指定；分解的各輸出和輸入相同。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。
- **求解器**：變步長求解時，會停在比較結果改變的時刻，停下時輸出已經是新的結果。定步長求解器不會另外停下，附近的誤差約與步長成正比。

## 比較 `compare`

`y = u1 運算子 u2`，成立時輸出真。要和固定的數值比較時，`u2` 接常數。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `operator` | 運算子 | `>` | `>`、`>=`、`<`、`<=`、`==`、`!=` |

- 輸入是 NaN 時，只有 `!=` 成立，其他都不成立。
- `==` 與 `!=` 要求數值完全相同，適合整數或固定不變的值。連續變化的訊號通常只是經過某個值，請改用 `>=` 或 `<=`。
- 以時間作為條件時使用 `>=`，例如「時間 >= 1」，在 1 秒當下就成立，與步階模組相同。
- 比較的結果又影響輸入時（例如溫度開關），可能在門檻附近來回切換；變步長求解會停止並說明原因。這種情形請改用[遲滯](nonlinear.md#遲滯-hysteresis)模組。

執行中可以更換運算子。

## 邏輯 `logic`

輸入與輸出都是布林。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `operator` | 運算 | `and` | 見下表 |
| `inputs` | 輸入個數 | 2 | 2 到 32；運算是 `not` 時不使用 |

### 可用的運算

| 代號 | 輸出為真的條件 |
|---|---|
| `and` | 全部為真 |
| `or` | 至少一個為真 |
| `nand` | 不是全部為真 |
| `nor` | 全部為假 |
| `xor` | 真的個數是奇數 |
| `xnor` | 真的個數是偶數（包含 0 個） |
| `not` | 輸入為假；只有一個輸入，埠名稱是 `u` |

執行中可以更換運算，但不能在 `not` 與其他運算之間更換，因為輸入埠不同。

## 切換開關 `switch`

`control` 為真時 `y = u1`，為假時 `y = u2`。`control` 是向量或矩陣時，每個元素各自選擇。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `kind` | 訊號型別 | `number` | `u1`、`u2` 與輸出的型別：`number` 是數值，`boolean` 是布林 |

兩個輸入一直都會計算，沒有被選到的輸入即使是 NaN 也不影響輸出。因此切換開關不能打斷代數迴路。

## 合併 `merge`

把所有輸入依序接成一個向量，例如純量 1 與向量 [2, 3] 得到 [1, 2, 3]。輸入可以是純量或向量，不能是矩陣。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `inputs` | 輸入個數 | 2 | 1 到 32 |
| `kind` | 訊號型別 | `number` | `number` 是數值，`boolean` 是布林 |

輸出一定是向量；只有一個純量輸入時，輸出是長度 1 的向量。

## 分解 `split`

把向量 `u` 依序分成 `y1`、`y2`…。例如長度為 `[2, 1]` 時，[1, 2, 3] 分成向量 [1, 2] 與純量 3。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sizes` | 各輸出的長度 | `[1, 1]` | 每個輸出一個正整數，共 1 到 32 個；長度 1 的輸出是純量 |
| `kind` | 訊號型別 | `number` | `number` 是數值，`boolean` 是布林 |

輸入的長度必須等於各輸出長度的總和，不能接純量或矩陣。

## 例子

水位介於 1 與 3 之間時開閥（1），否則關閥（0）；水位由 0 開始，每秒上升 1。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
level = model.add("labcontrol.sources.ramp", "水位")
low = model.add("labcontrol.sources.constant", "下限", {"value": 1})
high = model.add("labcontrol.sources.constant", "上限", {"value": 3})
above = model.add("labcontrol.logic.compare", "高於下限", {"operator": ">="})
below = model.add("labcontrol.logic.compare", "低於上限", {"operator": "<"})
both = model.add("labcontrol.logic.logic", "在範圍內", {"operator": "and"})
opened = model.add("labcontrol.sources.constant", "開", {"value": 1})
closed = model.add("labcontrol.sources.constant", "關", {"value": 0})
valve = model.add("labcontrol.logic.switch", "閥")
for source, target in [
    (level, (above, "u1")),
    (low, (above, "u2")),
    (level, (below, "u1")),
    (high, (below, "u2")),
    (above, (both, "u1")),
    (below, (both, "u2")),
    (both, (valve, "control")),
    (opened, (valve, "u1")),
    (closed, (valve, "u2")),
]:
    model.connect((source, "y"), target)

with Simulation(compile_model(model), step=1) as simulation:
    simulation.run(4, lambda s: print(f"{s.time:g} s：閥 {s.signals[-1]:g}"))
```

輸出：

```text
0 s：閥 0
1 s：閥 1
2 s：閥 1
3 s：閥 0
4 s：閥 0
```
