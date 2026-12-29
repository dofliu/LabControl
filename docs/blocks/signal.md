# 訊號處理模組

類型代號都以 `labcontrol.signal.` 開頭。輸入埠是 `u`，輸出埠是 `y`。

## 共同規則

- **取樣時刻**：偏移、偏移 + 週期、偏移 + 2 × 週期……，只在這些時刻計算，兩次取樣之間輸出保持不變。取樣週期與偏移必須是模擬步長的整數倍。
- **維度**：可接純量、向量與矩陣，每個元素各自計算，輸出的維度和輸入相同。
- **取樣前的高頻訊號**：頻率超過取樣頻率一半的訊號，取樣後會變成不存在的低頻訊號，這些模組無法移除，須縮短取樣週期或在取樣前以類比電路處理。
- **起始狀態**（三種濾波器）：預設視為先前一直是第一筆的值，因此感測器的讀值不會由 0 開始爬升。選擇「由 0 開始」時，和離散轉移函數相同，適合觀察步階響應。
- **回授**：目前的輸入在同一時刻就影響輸出，接成回授時可能形成代數迴路，須另外加入單位延遲。只有「由 0 開始」且第一個係數是 0 的二階區段與 FIR 濾波器例外。
- **單位**：濾波器、移動平均、RMS 與峰值的輸出和輸入相同。FIR 濾波器的係數寫明單位時才推導（沒有單位填 `1`），二階區段濾波器不推導。見[單位的檢查](../USER_GUIDE.md#單位的檢查)。
- **控制板**：三種濾波器與移動平均可以[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)（尚未實機驗證），RMS 與峰值還不能。截止頻率固定為轉換時的值，修改後須重新產生。
- 取樣週期與偏移不能在執行中調整。

## 濾波器 `filter`

由截止頻率與階數設計的 IIR 濾波器，方法和[濾波器設計](../USER_GUIDE.md#濾波器設計)的 `design_iir` 相同。每個二階區段計算

`y[k] = b0 u[k] + b1 u[k-1] + b2 u[k-2] - a1 y[k-1] - a2 y[k-2]`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `band` | 頻帶 | `lowpass` | `lowpass` 低通、`highpass` 高通、`bandpass` 帶通、`bandstop` 帶拒 |
| `family` | 種類 | `butterworth` | `butterworth` 通帶最平坦、`chebyshev` 衰減較快但通帶有漣波、`bessel` 波形失真與過衝最小 |
| `order` | 階數 | 2 | 1 到 20；愈高衰減愈快，延遲也愈長。帶通與帶拒的極點是階數的兩倍 |
| `cutoff` | 截止頻率 | 1 Hz | 必須低於取樣頻率的一半；帶通與帶拒時是較低的一個。可在執行中調整 |
| `upper` | 上截止頻率 | 2 Hz | 只用於帶通與帶拒，必須高於截止頻率。可在執行中調整 |
| `ripple` | 漣波 | 1 | 通帶的起伏（dB），0.001 到 12，只用於 Chebyshev |
| `initial` | 起始狀態 | `hold` | `hold` 視為先前一直是第一筆的值、`zero` 由 0 開始 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- Butterworth 與 Bessel 在截止頻率的倍率是 -3 dB（約 0.707）；Chebyshev 的截止頻率是漣波範圍的終點。
- 偶數階的 Chebyshev 低通與帶拒會使固定的輸入變小，需要保持大小時改用奇數階。
- 輸出會落後輸入，階數愈高、截止頻率愈低，落後愈多。放在控制迴路中會使迴路較容易振盪，須在模擬中確認。
- 執行中調整截止頻率時，由過去的輸入與輸出繼續計算，固定的輸出不會跳動。
- 截止頻率遠低於取樣頻率，使係數的捨入誤差會改變特性時，不能建立模組，須加長取樣週期。

## 二階區段濾波器 `sections`

使用已有的係數，例如設計的結果或其他裝置的濾波器。各區段依序串接，差分方程和上一個模組相同。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `sections` | 區段 | `[[0.2, 0, 0, 1, -0.8, 0]]` | 每一列依序是 b0 b1 b2 a0 a1 a2，1 到 50 列；一階的區段在 b2 與 a2 填 0 |
| `initial` | 起始狀態 | `hold` | `hold` 視為先前一直是第一筆的值、`zero` 由 0 開始 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 分母是 `a0 + a1 z⁻¹ + a2 z⁻²`，a1 與 a2 的正負號和差分方程中相反。a0 不是 1 時會自動換算。
- 不穩定的區段（極點大小不小於 1）不能使用。
- 係數隨取樣週期而定，改變取樣週期時必須重新設計。

## FIR 濾波器 `fir`

`y[k] = c0 u[k] + c1 u[k-1] + c2 u[k-2] + …`，沒有回授，因此一定穩定。係數對稱時，各頻率的延遲相同，波形不失真。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `coefficients` | 係數 | `[0.25, 0.5, 0.25]` | 由目前的輸入開始，1 到 10,001 個 |
| `initial` | 起始狀態 | `hold` | `hold` 視為先前一直是第一筆的值、`zero` 由 0 開始 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 係數對稱時，延遲是（係數的個數 - 1）/ 2 個取樣週期。

## 移動平均 `moving_average`

最近 N 筆輸入的平均值，包含目前這一筆。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `count` | 筆數 | 10 | 1 到 10,000 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 資料還不到 N 筆時，只計算已有的資料。
- 週期的干擾，例如 60 Hz 的電源，在 N × 取樣週期剛好是干擾週期的整數倍時可以完全移除。
- 延遲是（N - 1）/ 2 個取樣週期。

## RMS `rms`

最近 N 筆輸入的均方根：`√(平均(u²))`。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `count` | 筆數 | 10 | 1 到 10,000 |
| `remove_mean` | 先減去平均值 | 否 | 只計算變動的部分，也就是標準差（除以 N） |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 資料還不到 N 筆時，只計算已有的資料。
- 交流訊號的 N × 取樣週期應該是訊號週期的整數倍，否則結果會上下起伏。

## 峰值 `peak`

最近 N 筆輸入的最大或最小值。

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `count` | 筆數 | 10 | 1 到 10,000 |
| `kind` | 計算方式 | `absolute` | `absolute` 最大絕對值、`maximum` 最大值、`minimum` 最小值、`peak_to_peak` 峰對峰值 |
| `period` | 取樣週期 | 0.1 s | 至少 1 ns |
| `offset` | 取樣偏移 | 0 s | 必須小於取樣週期 |

- 資料還不到 N 筆時，只計算已有的資料。
- 只比較取樣時刻的值，兩次取樣之間的尖峰不會被計入。

## 由設計的結果建立

`add_filter` 把[濾波器設計](../USER_GUIDE.md#濾波器設計)的結果加入模型：IIR 使用「二階區段濾波器」，FIR 使用「FIR 濾波器」，由 `from_coefficients` 輸入且含有分母的係數使用「離散轉移函數」（只能由 0 開始）。取樣週期預設是設計時取樣率的倒數；取樣率由量測資料求得而有尾數時，以 `period` 指定整齊的值，相差不可超過 0.1%。

## 例子

2 V 的直流加上振幅 0.5 V 的 50 Hz 干擾（例如每分鐘 3000 轉的馬達），每秒取樣 1000 次。移動平均的 20 筆剛好是干擾的一個週期，因此完全移除；RMS 減去平均值後，得到干擾的 0.5/√2 V。

```python
from labcontrol.analysis.filters import Band, design_iir
from labcontrol.blocks.library import load_library
from labcontrol.blocks.signal_processing import add_filter
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

window = {"count": 20, "period": 0.001}
model = Model(load_library())
raw = model.add(
    "labcontrol.sources.sine", "量測", {"amplitude": 0.5, "frequency": 50, "bias": 2}
)
design = design_iir(Band.LOWPASS, 10, 1000, stopband=50, attenuation=40)
print(design.description)
blocks = [
    add_filter(model, design, "低通"),
    model.add("labcontrol.signal.moving_average", "移動平均", window),
    model.add("labcontrol.signal.rms", "干擾的 RMS", {**window, "remove_mean": True}),
    model.add("labcontrol.signal.peak", "峰對峰值", {**window, "kind": "peak_to_peak"}),
]
for block in blocks:
    model.connect((raw, "y"), (block, "u"))

plan = compile_model(model)
where = {signal.ref.block_id: i for i, signal in enumerate(plan.signals)}
with Simulation(plan, step=0.001) as simulation:
    simulation.run(1)
    for block in blocks:
        print(f"{model.node(block).name}：{simulation.signals[where[block]]:.4f}")
```

輸出：

```text
3 階 Butterworth 低通，截止頻率 10 Hz
低通：2.0036
移動平均：2.0000
干擾的 RMS：0.3536
峰對峰值：1.0000
```
