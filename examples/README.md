# 範例

範例只由內建模組組成，沒有使用自訂程式碼。另有可以[匯入並分析的資料](#匯入資料並分析)。每個 `.lcmodel` 檔都可以直接檢查與執行：

```bash
labcontrol check examples/dc_motor_speed.lcmodel
labcontrol run examples/dc_motor_speed.lcmodel -o 輸出
```

`run` 會在 `輸出` 資料夾產生 CSV，可以用 Excel 畫圖。也可以用 `labcontrol gui 模型檔` 在圖形介面執行並觀看波形。

質量－彈簧－阻尼與直流馬達各附一個同名的面板檔（`.lcpanel`），開啟模型時會自動載入：

1. 執行 `labcontrol gui examples/mass_spring_damper.lcmodel`，切換到「操作面板」。
2. 勾選工具列的「持續執行」。範例只有幾秒，不勾選時很快就結束。
3. 馬達的反應很快，倍速改選 0.1 倍；質量－彈簧－阻尼使用 1 倍。
4. 按「執行」後拖動滑桿，波形、儀表與動畫會跟著改變。波形圖的時間視窗可改為「最近」一段時間。

> 除了兩個 SG90 的範例，所有參數都是為了示範而假設的整數值，不是特定產品的規格。所有範例都沒有和實體比對。

## RC 電路 `rc_circuit.lcmodel`

`C dv/dt = (Vs − v) / R`。電阻 1 kΩ、電容 10 µF，電源在 10 ms 時由 0 V 變成 5 V。時間常數是 10 ms，因此 20 ms 時電容電壓是 3.161 V（63.2%）。

## 串聯 RLC 電路 `rlc_circuit.lcmodel`

`L di/dt = Vs − R i − v`，`C dv/dt = i`。電阻 4 Ω、電感 10 mH、電容 100 µF，電源同上。自然頻率 1000 rad/s、阻尼比 0.2，因此電容電壓會衝到 7.633 V，再振盪收斂到 5 V。

## 質量－彈簧－阻尼 `mass_spring_damper.lcmodel`

`m a = F − c v − k x`。質量 1 kg、阻尼 2 N·s/m、彈簧 100 N/m，0.5 s 時施加 10 N。位移最大 0.173 m，最後停在 0.1 m。

要觀察頻率響應時，把「步階力」的 `final_value` 改成 0，再把「正弦力」的 `amplitude` 改成 1，並調整 `frequency`；面板上有這三個滑桿。共振約在 1.6 Hz。

## 直流馬達速度控制 `dc_motor_speed.lcmodel`

`L di/dt = V − R i − K ω`，`J dω/dt = K i − T − b ω`。以取樣週期 1 ms 的離散 PI 控制轉速，與實際的數位控制器相同。

| 參數 | 數值 | 參數 | 數值 |
|---|---|---|---|
| 電阻 R | 2 Ω | 摩擦 b | 1e-5 N·m·s/rad |
| 電感 L | 1 mH | 電壓上下限 | ±24 V |
| 轉矩與反電動勢常數 K | 0.05 | 比例增益 | 0.2 V·s/rad |
| 轉動慣量 J | 5e-5 kg·m² | 積分增益 | 5 V/rad |

- 20 ms 時目標轉速由 0 變成 200 rad/s。電壓先停在上限 24 V，接近目標時才降下來。
- 350 ms 時加上 0.1 N·m 的負載，轉速降到約 187 rad/s 後逐漸恢復。
- 啟動時電流最大約 11.5 A。實際的驅動器通常另有電流限制，這個模型沒有包含。

以下程式比較抗積分飽和的效果。在專案目錄執行：

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.modelfile import load_model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

opened = load_model("examples/dc_motor_speed.lcmodel", load_library())
model, settings = opened.model, opened.settings
controller = next(node.id for node in model.nodes if node.name == "速度控制器")

for method in ("none", "clamping"):
    model.set_params(controller, {"anti_windup": method})
    with Simulation(compile_model(model), settings.step, settings.solver) as simulation:
        simulation.run("0.35")
    speed = next(s for s in simulation.result["示波器"].series if s.name == "轉速")
    print(f"{method}：加上負載前的最高轉速 {speed.values.max():.1f} rad/s")
```

輸出：

```text
none：加上負載前的最高轉速 204.5 rad/s
clamping：加上負載前的最高轉速 200.0 rad/s
```

## 由控制板控制的馬達 `motor_on_board.lcmodel`

`J dω/dt = K i − T − b ω`，`i = (V − K ω) / R`。控制器收在子系統「轉速控制器」中，每個輸入先經過零階保持，因此可以[轉成控制板的程式](../docs/USER_GUIDE.md#產生控制器程式)，也是 [R2 實機測試](../docs/hw_tests/R2.md)使用的模型。在電腦上執行時不需要控制板。

- R、K、b 與電壓上下限和上一個範例相同。轉動慣量改為 5e-4 kg·m²，並忽略電感，因為電氣時間常數只有 0.5 ms，遠短於取樣週期 20 ms。
- 離散 PI 的比例增益 0.2 V·s/rad、積分增益 0.5 V/rad。
- 0.2 s 時目標轉速變成 200 rad/s，電壓先停在上限 24 V；2.5 s 時加上 0.1 N·m 的負載，轉速降低後逐漸恢復。

## SG90 位置響應 `sg90_position.lcmodel`

以[位置伺服](../docs/blocks/actuators.md)模組模擬 SG90 舵機沒有負載時的轉動。脈寬由 1450 µs（0°）開始，改變三次：

| 改變的時刻 | 脈寬 | 結果 |
|---|---|---|
| 0.11 s | 1925 µs | 0.12 s 的更新才讀到，再轉 75 ms，0.195 s 到達 45° |
| 0.51 s | 1933 µs | 只改變 8 µs，小於死區，不動 |
| 0.91 s | 975 µs | 0.92 s 開始轉，1.07 s 到達 −45° |

| 參數 | 數值 | 說明 |
|---|---|---|
| 脈寬與角度 | 500 µs 對應 −90°、2400 µs 對應 90° | 約 10.6 µs/度 |
| 速度上限 | 600°/s | 0.1 s 轉 60°，4.8 V、無負載 |
| 死區 | 10 µs | 約 0.95° |
| 更新週期 | 20 ms | 50 Hz 的脈波 |

數值是資料手冊的典型值，來源：[資料手冊 1](https://wiki.cis.iwate-u.ac.jp/~toy/EXP/hardware/SG90.pdf)、[資料手冊 2](https://tams.informatik.uni-hamburg.de/lehre/2023ss/vorlesung/es/doc/sg90.pdf)（列於[藍圖](../docs/BLUEPRINT.md) 5.5）。各批次的差異很大，**還沒有以實測修正，不可當成實體的行為**。模型也沒有包含加減速與負載。

角度在「示波器」，單位是 rad；脈寬的數值小得多，另外記錄在「脈寬波形」。檢查模型時會提示脈寬的來源沒有單位，不影響執行。

## SG90 的實測動作 `sg90_steps.lcmodel`

和 [R3 實機測試](../docs/hw_tests/R3.md)的速度影片相同的命令：由 0 s 開始，脈寬每 1.007 s 在 2000 與 1000 µs 之間切換，共 10 次。時間 0 是指示燈第一次亮起，因此可以直接和影片量測的角度比對。

參數和上一個範例相同，是資料手冊的典型值，**還沒有以實測修正**。每次移動 94.7°，需要 0.158 s；每次等待 0 到 20 ms 才讀到新的脈寬。

## 匯入資料並分析

`data/` 中的 CSV 用來練習由匯入到繪圖的流程，只需要工作區視窗，不必寫程式。

> 這些資料由 `tools/make_example_data.py` 的公式與固定的亂數計算產生，**不是實測資料**，檔案的第一行也有註明。公式中的數值就是正確答案，可以用來檢查分析的結果。

先執行 `labcontrol`，按工具列的「工作區」（Ctrl+Shift+W），再依下列步驟操作。每次按「加入工作區」後，結果會自動選取，可以直接進行下一步。

### 振動訊號分析 `data/vibration.csv`

馬達座的加速度，每秒 1000 筆，共 6 秒。內容是三個弦波、開始時的暫態、感測器的緩慢漂移與雜訊。

1. 按「匯入資料」並選擇檔案，確認時間欄的單位是 ms，按「匯入」。
2. **移除暫態**：按「時間整理」，在「開始」填入 `1`，加入工作區。
3. **移除漂移**：按「濾波器」，「保留的頻率」選高通，截止頻率填 `5`，「起始與方向」選「往返各一次，沒有延遲」，加入工作區。
4. **找出頻率**：按「頻譜分析」，表格列出三個弦波。

| 頻率 (Hz) | 振幅 (m/s²) | 公式中的數值 |
|---:|---:|---|
| 29.3002 | 1.99944 | 29.3 Hz、2.0 m/s² |
| 58.6 | 0.60248 | 58.6 Hz、0.6 m/s² |
| 137.201 | 0.299229 | 137.2 Hz、0.3 m/s² |

5. 按住 Ctrl 選取「加速度_區段」與「加速度_區段_濾波」，比較濾波前後的波形，再按「儲存」存成工作區檔。

58.6 Hz 剛好是 29.3 Hz 的兩倍。若 29.3 Hz 是轉速，則約為 1758 rpm。

### 壓力感測器校正 `data/pressure_calibration.csv`、`data/pressure_filling.csv`

第一個檔案是 0 到 500 kPa 來回各 11 點的標準壓力與感測器電壓；第二個是容器充氣 60 秒的電壓，中間有 3 筆沒有資料。

1. 依序匯入兩個檔案。校正的檔案沒有時間欄。
2. **補上缺值**：選取「電壓」，按「時間整理」，方式選「換成固定的間隔」，加入工作區。缺少的 3 筆由前後的資料內插。
3. **校正**：選取「標準壓力」，按「曲線擬合」。x 會自動選擇「校正電壓」。結果是壓力 = 124.941 × 電壓 − 62.2917，公式中的數值是 125 與 −62.5。切換到「殘差」，確認沒有明顯的形狀。
4. **換算**：在同一個對話框的「換算讀值」選「電壓_重取樣」，加入工作區，得到「電壓_重取樣_換算」（kPa）與區間。
5. **估計時間常數**：選取「電壓_重取樣_換算」，再按「曲線擬合」，種類選「自訂的算式」，填入 `P * (1 - exp(-t / tau))` 並按 Enter。P 的起始值填 `300`、單位 `kPa`，tau 填 `10`、單位 `s`。結果是 P = 399.945 kPa、tau = 11.9902 s，公式中的數值是 400 與 12。

第 5 步列出 tau 的 95% 區間是 11.986 到 11.994 秒，沒有包含正確的 12 秒。原因是校正的誤差對每一筆讀值都相同，不會出現在殘差中，所以**這個區間只反映讀值的雜訊，實際的誤差比它大**。

## 驗證

`data/` 的兩個流程由 `tests/test_workbench_examples.py` 以滑鼠與鍵盤走完，並和公式及直接以 NumPy、SciPy 計算的結果比對，見 [M4 驗收報告](../docs/reports/M4.md)。


`tests/test_examples.py` 把每個範例和解析解、矩陣指數精確解或 python-control 比對，結果見 [M1 驗收報告](../docs/reports/M1.md)。`tests/test_from_blank.py` 只用滑鼠與鍵盤，由空白畫面建立 RLC 電路與直流馬達，內容和範例檔相同，見 [M3 驗收報告](../docs/reports/M3.md)。`tests/test_example_panels.py` 在執行中拖動面板的滑桿，再和精確解比對，結果見 [M2 驗收報告](../docs/reports/M2.md)。
