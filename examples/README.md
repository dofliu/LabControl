# 範例

範例只由內建模組組成，沒有使用自訂程式碼。每個 `.lcmodel` 檔都可以直接檢查與執行：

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

> 所有參數都是為了示範而假設的整數值，不是特定產品的規格，也沒有和實體比對。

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

## 驗證

`tests/test_examples.py` 把每個範例和解析解、矩陣指數精確解或 python-control 比對，結果見 [M1 驗收報告](../docs/reports/M1.md)。`tests/test_from_blank.py` 只用滑鼠與鍵盤，由空白畫面建立 RLC 電路與直流馬達，內容和範例檔相同，見 [M3 驗收報告](../docs/reports/M3.md)。`tests/test_example_panels.py` 在執行中拖動面板的滑桿，再和精確解比對，結果見 [M2 驗收報告](../docs/reports/M2.md)。
