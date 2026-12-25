# 使用說明

適用版本：0.2.0。本檔只說明已經可以使用的功能。

## 安裝

步驟見 [README](../README.md#安裝)。安裝後執行 `labcontrol info`，必要套件都應顯示版本編號。

## 開啟程式

執行 `labcontrol` 或 `python -m labcontrol`，會出現主視窗。要直接載入模型檔時執行 `labcontrol gui 模型檔`。

圖形介面目前可以開啟並執行模型檔、顯示波形與方塊圖，並以操作面板調整參數；可以在方塊圖加入模組，但還不能連線與存檔，也不能輸出 CSV 或連接硬體，進度見 [ROADMAP](../ROADMAP.md)。需要 CSV 時，使用[命令列](#在命令列檢查與執行)。

### 開啟模型檔

按「開啟」（Ctrl+O）選擇 `.lcmodel` 檔，例如 `examples` 資料夾中的範例。視窗分成三部分：

- **上方**：模組與連線數，以及求解器、步長與結束時間。
- **中間**：左邊有「[波形圖](#波形圖)」與「[方塊圖](#方塊圖)」兩個分頁，右邊也有兩個分頁：「訊號目前值」列出每個訊號，「[操作面板](#操作面板)」用來調整參數。訊號的數值一律是 SI；沒有指定單位時，單位欄是空白。
- **下方**：檢查結果與執行時的錯誤，包含原因與修正方式。有錯誤的模型可以開啟，但修正後才能執行。

### 控制執行

| 按鈕 | 快速鍵 | 作用 |
|---|---|---|
| 執行／繼續 | F5 | 由時刻 0 開始，或由暫停處繼續 |
| 暫停 | F6 | 目前這一步算完後暫停 |
| 單步 | F10 | 暫停時前進一步。尚未執行或已結束時，先算完時刻 0 再暫停 |
| 停止 | Shift+F5 | 停止；再次執行時由時刻 0 開始 |

- 「倍速」可以隨時改變，不影響計算結果。1 倍與實際時間相同。
- 勾選「持續執行」後，到達結束時間也不停止，直到按「停止」。適合一邊執行一邊用操作面板調整參數。執行中也可以改變；取消勾選時若已超過結束時間，會立即完成。這項設定不會寫回模型檔。
- 左下角顯示狀態、時間與實際的倍速。電腦算不夠快時會顯示「計算追不上設定的倍速」。
- 執行中不能開啟其他模型檔，須先停止。
- 停止後一直顯示「正在停止」，表示目前這一步還沒算完；自訂程式碼若有無窮迴圈，只能關閉程式。

### 波形圖

顯示示波器資料或記錄到工作區模組所記錄的訊號，執行中會持續更新。模型有多個記錄模組時，由左上角選擇。

| 操作 | 作用 |
|---|---|
| 時間視窗 | 顯示全部，或最近一段時間（10 微秒至 5000 秒） |
| 暫停檢視 | 畫面停在目前的範圍，模擬繼續執行。再按一次回到最新的資料 |
| 滾輪、拖曳 | 縮放與移動，並自動啟用「暫停檢視」 |
| 游標 | 顯示 A、B 兩條可拖曳的線，下方的表列出兩處的數值與相差 |
| 表格的核取方塊 | 顯示或隱藏一條曲線 |

- 游標會停在最近的一筆紀錄，讀到的是記錄的數值，不是內插的結果。超出資料範圍時是空白。
- 顯示中的曲線單位都相同時，單位標在縱軸；不同時請看表格。沒有指定單位的訊號，單位是空白。所有曲線共用同一個縱軸，大小相差很多時，可隱藏較大的曲線。
- 離散、布林與列舉訊號畫成階梯。向量與矩陣的每個元素是一條曲線；最多列出 32 條，預設顯示前 8 條。
- 資料很多時，每一小段時間只畫頭、尾、最大與最小值，因此尖峰不會消失；放大後可以看到每一筆。
- 最多顯示最近 100 萬筆；資料來不及讀取時曲線會斷開。這兩種情形都會在圖的下方說明，記錄的資料不受影響。

### 方塊圖

顯示模型的模組與連線。目前可以檢視、移動與加入模組，還不能刪除、連線或修改參數。改變也還不能存檔：重新開啟檔案會回到原本的內容，關閉時不會詢問。

#### 加入模組

左側的「模組面板」依類別列出模組庫，下方是選取的模組的說明。按上方的「模組面板」可以隱藏，讓方塊圖更寬。

| 操作 | 作用 |
|---|---|
| 拖曳模組到方塊圖 | 放在滑鼠的位置並對齊格線；拖曳時以虛線框表示會放在哪裡 |
| 按兩下，或選取後按 Enter | 放在畫面中央附近的空位 |
| 在搜尋欄輸入文字 | 比對名稱、說明、類別與英文代號，例如「積分」或 `gain`；以空白分隔多個詞。名稱最符合的會先選取，按 Enter 就能加入 |

- 加入後會重新檢查模型，先前的執行結果會清除；操作面板調整過的參數會保留。多數模組的輸入必須連接，因此加入後模型通常暫時無法執行。
- 加錯時目前還不能刪除，重新開啟檔案即可回到原本的內容。
- 執行或暫停中不能加入模組，須先停止。
- 無法載入的外掛列在清單最後的「停用的外掛」，點選可看到原因與修正方式。

#### 檢視與移動

| 操作 | 作用 |
|---|---|
| 滾輪、「放大」「縮小」 | 縮放；滾輪以滑鼠的位置為中心 |
| 按住中鍵拖曳，或按住空白鍵再拖曳 | 平移 |
| 「全部顯示」、Home | 回到看得見所有模組的大小 |
| 點選、按住 Ctrl 點選、在空白處拖曳 | 選取一個、增減選取、框選 |
| Ctrl+A、Esc | 全選、取消選取 |
| 拖曳模組、方向鍵 | 移動選取的模組，並對齊格線。拖曳途中按 Esc 可取消 |

- 方塊中央是模組的類型，下方是模組的名稱。有多個埠時會標出埠的名稱；加減與乘除標出運算符號。縮小後只顯示名稱，滑鼠停在模組上可以看到完整說明。
- 沒有連接的埠畫成 `>`。紅色虛線的模組無法使用，紅色虛線的連線有一端的埠已經不存在，原因列在視窗下方。
- 連線目前畫成直線，可能經過其他模組；移動模組可以看得比較清楚。
- 檔案中沒有位置的模組會自動排列。
- 執行中也可以移動模組，不影響模擬。

### 操作面板

最快的方式是開啟附有面板的範例：`examples/dc_motor_speed.lcmodel` 或 `examples/mass_spring_damper.lcmodel`，做法見[範例說明](../examples/README.md)。

以下自己建立面板。開啟 `examples/rc_circuit.lcmodel`，用滑桿改變電源電壓：

1. 切換到「操作面板」，按「加入元件…」。
2. 元件選「輸入：滑桿」，模組選「電源電壓」，參數選「最終值」。範圍會依目前的值自動填入，可以修改。
3. 按「加入」。再用同樣方式加入「顯示：儀表」，模組選「電容電壓」。
4. 勾選「持續執行」，倍速選 0.01 倍後執行。0.01 秒（實際約 1 秒）之後拖動滑桿，波形與儀表會跟著改變。

| 欄位 | 說明 |
|---|---|
| 元件 | 輸入：旋鈕、滑桿、按鈕、開關、數值輸入、下拉選單。顯示：指示燈、儀表、液位、數值顯示、[機構動畫](#機構動畫) |
| 模組、參數或輸出 | 只列出這種元件可以使用的項目 |
| 元素 | 向量或矩陣才會出現，由 1 開始編號；矩陣先填列，再填欄 |
| 換算單位 | 元件要使用的單位，例如 `rpm`。空白時和模型相同 |
| 開的值、關的值 | 用開關或按鈕控制數值或選項時，兩種狀態各對應的值 |
| 區段 | 儀表與液位的警示範圍，每行一段，例如 `250 至 300 = 紅 過高` |

- 執行中、暫停或停止時都可以調整。沒有在執行時，調整在下次執行才生效。
- 調整不會寫回模型檔，但會保留到下次執行，直到重新開啟檔案。「已調整 N 個參數」列出和模型檔不同的參數，可以全部或個別還原。
- 元件下方的紅字說明問題，例如參數不接受的值。綁定失效的元件會停用，不影響其他元件。
- 含有自訂程式碼的模型，要執行並同意之後才能加入元件。

#### 機構動畫

以線、矩形、圓等基本圖形組成畫面，位置與大小隨訊號改變。`examples/mass_spring_damper.lcmodel` 的面板已有一個滑車，也可以自己加入一個：

1. 按「加入元件…」，元件選「顯示：機構動畫」。
2. 「訊號」已有一列，名稱是 `x`，輸出改選「位移 輸出」。算式以這個名稱使用訊號；需要更多訊號時，按「加入訊號」。
3. 「圖形」改成下列內容，左、右、下、上邊界填 -1.1、1.1、-0.1、0.9。

   ```text
   # 位移放大 3 倍，比較容易看清楚
   線 -1, 0, 1, 0, 顏色=灰, 粗細=4
   多邊形 -1, 0, -1, 0.6, -0.9, 0.6, -0.9, 0, 顏色=灰
   彈簧 -0.9, 0.3, 3*x - 0.2, 0.3, 0.15, 圈數=8
   矩形 3*x, 0.3, 0.4, 0.4, 顏色=藍
   圓 3*x - 0.1, 0.05, 0.05
   圓 3*x + 0.1, 0.05, 0.05
   ```

4. 按「加入」後執行。

同一個元件也可以畫水槽，訊號 `h` 是液位：

```text
矩形 0, h/2, 1, h, 顏色=藍
線 -0.5, 1.2, -0.5, 0, 0.5, 0, 0.5, 1.2, 粗細=3
```

每行一個圖形，後面的在上方；`#` 開頭的行是說明。

| 圖形 | 必填的數值 | 可加上的設定 |
|---|---|---|
| 線 | x1, y1, x2, y2，後面可再加更多點 | 顏色、粗細 |
| 多邊形 | x1, y1, x2, y2, x3, y3，後面可再加更多點 | 顏色、粗細、空心 |
| 矩形 | 中心 x, 中心 y, 寬, 高 | 角度、顏色、粗細、空心 |
| 圓 | 中心 x, 中心 y, 半徑 | 顏色、粗細、空心 |
| 彈簧 | x1, y1, x2, y2, 寬 | 圈數、顏色、粗細 |
| 箭頭 | x1, y1, x2, y2 | 顏色、粗細 |
| 文字 | 中心 x, 中心 y, 字高, "內容" | 顏色 |

- 設定寫成 `顏色=紅`；空心只寫 `空心`。顏色可用黑、灰、藍、綠、黃、紅，深色背景時黑色改為白色。
- 必填的數值與角度可以是算式：`+ - * / **`、括號、`pi`，以及 `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2`、`sqrt`、`hypot`、`abs`、`min`、`max`、`radians`、`degrees`。粗細（畫面的點）與圈數只能是數字。
- 座標向右與向上為正，水平與垂直的比例相同。角度以弧度計算，逆時針為正；要用度時寫成 `角度=radians(30)`。
- 訊號的值使用「換算單位」，空白時和模型相同。布林訊號是 1 或 0，不能使用列舉。
- 算不出位置（例如除以 0）、大小是負數，或整個圖形在畫面以外時，元件下方會說明。

#### 編輯元件

按「編輯面板」進入編輯，完成後按「完成編輯」。編輯時元件變灰，操作不會改變參數；模擬可以繼續執行。

| 操作 | 滑鼠 | 鍵盤 |
|---|---|---|
| 選取 | 點選；按住 Ctrl 或 Shift 點選可複選；由空白處拖曳可框選 | 空白鍵選下一個，Shift＋空白鍵選上一個，Ctrl＋A 全選 |
| 移動 | 拖曳元件 | 方向鍵 |
| 修改 | 雙擊元件，或「修改…」 | Enter |
| 複製 | 「複製」 | Ctrl＋D |
| 縮放 | 只選一個時，拖曳八個控制點 | Shift＋方向鍵，改變右側或下側 |
| 取消 | — | Esc 放棄進行中的拖曳，或取消選取 |
| 刪除 | 「刪除」 | Delete 或 Backspace |
| 復原、重做 | 「復原」、「重做」 | Ctrl＋Z、Ctrl＋Y 或 Ctrl＋Shift＋Z |

- 選取兩個以上時，「排列」可以對齊或統一大小；等距排列需要三個以上。相同寬度與高度以最先選取的元件為準。
- 移動與縮放會對齊 10 點的格線。元件不能縮得比內容需要的大小更小。
- 元件可以重疊，後加入的在上方。視窗較小時以捲動查看，位置不會改變。
- 「修改…」可以改變元件種類、綁定與屬性，位置不變。換成另一個相同單位的參數或訊號時，保留換算單位與範圍；單位不同時，清除換算單位，輸入元件的範圍也依新的參數重新建議。
- 複製的元件綁定相同的參數或訊號，再用「修改…」改成其他對象。
- 復原最多 100 步，包含加入、修改、複製、移動、縮放、排列與刪除，不在編輯模式時也可以按「復原」。它只改變面板，不會還原已調整的參數。

#### 儲存面板

由「檔案」選單的「儲存面板」（Ctrl＋S）存成 `.lcpanel` 檔。建議和模型檔放在同一個資料夾並使用相同的名稱，例如 `motor.lcmodel` 與 `motor.lcpanel`，之後開啟模型時會自動載入。

- 分頁名稱「操作面板 *」的星號表示有未儲存的改變。這時關閉程式或開啟其他檔案，會先詢問是否儲存。
- 同一個模型可以有多個面板：用「另存面板…」改存其他名稱，再由「開啟面板檔…」載入。須先開啟模型。
- 存檔的內容是元件的種類、屬性、綁定與位置。**已調整的參數不會存檔**，下次開啟時是模型檔的值。
- 儲存與載入都不會改變模型檔。
- 訊息出現「面板綁定的模組「甲」現在是「乙」」時，表示模型在面板存檔後改過。可能只是改名，也可能變成不同的模組；確認元件的綁定後，再存檔一次就不再提示。
- 自動載入的面板檔損壞時，模型仍可使用，原因列在下方訊息中，檔案不會被改變。

### 含有自訂程式碼的模型

開啟檔案不會執行程式碼。第一次按「執行」或「單步」時會先顯示全文，按「同意並執行」才會開始；按「取消」則不執行任何程式碼。每次開啟檔案都要重新同意。

> 自訂程式碼沒有隔離保護，擁有與 LabControl 相同的權限。不清楚用途的程式碼不要同意。

## 從範例開始

[`examples/`](../examples/README.md) 有四個可以直接執行的模型檔，涵蓋電路、機械與馬達控制：

```bash
labcontrol run examples/dc_motor_speed.lcmodel -o 輸出
```

## 用 Python 建立並執行模型

目前內建九類模組，公式、參數與可直接執行的例子見各自的說明：

- [訊號源](blocks/sources.md)：常數、步階、斜坡、正弦、方波、脈衝、時鐘。
- [數學](blocks/math.md)：加減、乘除、增益、絕對值、最大最小、數學函數。
- [邏輯與路由](blocks/logic.md)：比較、邏輯、切換開關、合併、分解。
- [連續動態](blocks/continuous.md)：積分、轉移函數、狀態空間。
- [離散動態](blocks/discrete.md)：單位延遲、零階保持、離散轉移函數。
- [非線性](blocks/nonlinear.md)：飽和、死區、遲滯。
- [輸出](blocks/output.md)：示波器資料、終端、記錄到工作區。
- [控制器](blocks/control.md)：PID。
- [自訂](blocks/custom.md)：Python 函數。

可以組成並模擬連續系統，例如[質量－彈簧－阻尼](blocks/continuous.md#例子)，也可以用離散控制器控制連續的受控體，例如[取樣控制](blocks/discrete.md#例子)，以遲滯模組做[溫度開關](blocks/nonlinear.md#例子)，或以 [PID](blocks/control.md) 控制受控體，包含輸出限制與手動自動切換。要取得模擬資料時，把訊號接到示波器資料或記錄到工作區模組，模擬後由 `simulation.result` 讀取時間、名稱、單位與數值，寫法見[取得結果](blocks/output.md#取得結果)。也可以用 `on_step` 在每一步執行自己的函式。

記錄筆數有上限（預設 100 萬筆，可調整）。達到上限時會出現 `RecordingLimitWarning` 警告，並說明少的是最早還是後來的資料。

除以零或超出定義域（例如負數開根號）時，輸出是無限大或 NaN。這個值進入積分等狀態時模擬會停止，錯誤訊息會指出它最先在哪個模組出現。

## 執行中暫停、單步與調整倍速

`Execution` 在背景執行模擬，不必等到結束才能操作。以下接續[下一節](#存檔與載入)建立的 `simulation`；一個模擬同時只能由一個 `Execution` 執行：

```python
from labcontrol.engine.execution import Execution

with Execution(simulation, stop_time="2", speed=10) as execution:
    execution.start(paused=True)     # 算完時刻 0 就暫停
    execution.step()                 # 前進一步
    execution.wait()                 # 等到暫停或結束
    print(f"{execution.status.state.value}，{execution.status.time:g} s")
    execution.resume()
    execution.wait()
    print(f"{execution.status.state.value}，{execution.status.time:g} s")
```

輸出：

```text
已暫停，0.01 s
已完成，2 s
```

- 其他操作：`pause()` 暫停、`stop()` 停止、`set_speed(倍速)` 改變倍速。離開 `with` 時會自動停止。
- 倍速 1 與實際時間相同，2 是兩倍快，`None` 是不限速。不指定 `stop_time` 時一直執行到停止為止。
- 電腦算不夠快時，`status.behind` 為 True，`status.actual_speed` 是實際的倍速。結果的數值不受倍速影響。
- 發生錯誤時狀態是「發生錯誤」，原因在 `status.error`，不會直接顯示在畫面上。
- 停止與暫停都在目前這一步算完後生效；自訂程式碼若有無窮迴圈，無法中斷。

### 執行中調整參數與讀取波形

繼續使用同一個 `simulation`；`plant` 與 `scope` 是[下一節](#存檔與載入)加入模組時取得的識別碼：

```python
from labcontrol.engine.execution import Execution

reader = simulation.reader(scope)
with Execution(simulation, speed=None) as execution:
    execution.start(paused=True)
    for _ in range(100):
        execution.step()
    execution.wait()
    print(f"讀到 {len(reader.read().record.time)} 筆")
    execution.tune(plant, {"numerator": [3.0]})   # 增益改為 3
    for _ in range(100):
        execution.step()
    execution.wait()
    new = reader.read()                           # 只有新增的資料
    print(f"新增 {len(new.record.time)} 筆，最後的值 {new.record.series[0].values[-1]:.4f}")
```

輸出：

```text
讀到 101 筆
新增 100 筆，最後的值 2.0411
```

- `tune` 可以在執行中、暫停或尚未開始時呼叫，在兩個時間步之間生效。參數不合格時立即顯示原因，模擬不受影響。說明文件中標示為可調的參數才能調整。
- 參數只改變正在執行的模擬，不會寫回模型或模型檔。
- `reader.read()` 回傳上次讀取之後新增的資料。讀取太慢而遺漏的筆數在 `missed`；重新開始模擬後，`restarted` 為 True。
- 加上 `keep=True` 時，這次的值至少維持一個時間步，之後對相同參數的調整延到下一步。需要短暫改變參數、又要確保模擬看得到時使用。
- `execution.params(識別碼)` 是模組目前的參數，包含還沒有生效的調整。
- `execution.latest` 是目前時刻與所有訊號的值，順序與 `simulation.plan.signals` 相同。
- 執行中只能使用上述方法與 `simulation.result`；`simulation` 的其他內容要在暫停或結束後才可以讀取。

## 存檔與載入

模型與模擬設定可以一起存成副檔名 `.lcmodel` 的文字檔：

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

library = load_library()
model = Model(library)
source = model.add("labcontrol.sources.step", "輸入", {"step_time": Quantity(500, "ms")})
plant = model.add("labcontrol.continuous.transfer_function", "受控體")
scope = model.add("labcontrol.output.scope", "示波器")
model.connect((source, "y"), (plant, "u"))
model.connect((plant, "y"), (scope, "u1"))
save_model("first_order.lcmodel", model, SimulationSettings(solver="rk4", step="0.01", stop_time="2"))

opened = load_model("first_order.lcmodel", library)
for problem in opened.model.check().problems:
    print(problem)
s = opened.settings
with Simulation(compile_model(opened.model), s.step, s.solver, rtol=s.rtol, atol=s.atol) as simulation:
    simulation.run(s.stop_time)
record = simulation.result["示波器"]
print(f"{record.time[-1]:g} s：{record.series[0].values[-1]:.4f}")
```

輸出：

```text
2 s：0.7769
```

- 檔案保留輸入時的單位。相同的模型存出相同的文字，適合用 git 管理；自訂程式碼逐行儲存，改一行只會改變檔案的一行。
- 模組在方塊圖上的位置也會存檔。以 Python 建立的模型沒有位置，可用 `labcontrol.apps.diagram` 的 `place_missing(model)` 自動排列；圖形介面開啟時也會自動排列。位置不影響模擬。
- 缺少外掛或參數有問題時仍可開啟，`check()` 會列出原因。這些模組的資料會保留，再次存檔不會遺失；處理好之前不能模擬。
- 舊版檔案會自動升級，磁碟上的檔案不變，直到再次存檔。較新版本的檔案無法開啟，須更新 LabControl。
- 開啟檔案不會執行檔案中的任何內容。

### 含有自訂程式碼的檔案

檔案含有 [Python 函數](blocks/custom.md)模組時，`check()` 會列出「尚未同意執行」，同意之前不能模擬。先看過 `model.pending_code` 列出的全文，確認來源可信後，再執行 `model.approve_code(model.pending_code)`。每次開啟檔案都要重新同意。命令列的做法見[下方](#執行含有自訂程式碼的檔案)。

> 自訂程式碼沒有隔離保護，擁有與 LabControl 相同的權限。不清楚用途的程式碼不要同意。

## 在命令列檢查與執行

以上一節存成的 `first_order.lcmodel` 為例：

```bash
labcontrol check first_order.lcmodel    # 只檢查，不模擬
labcontrol run first_order.lcmodel      # 模擬並輸出 CSV
```

`run` 顯示：

```text
已輸出 first_order-示波器.csv（201 筆）
模擬完成：rk4，步長 0.01 秒，到 2 秒
```

`check` 列出模型與模擬設定的問題，包含代數迴路，以及不能被步長整除的取樣週期與結束時間。

`run` 的選項：

| 選項 | 說明 |
|---|---|
| `-o 資料夾` | 輸出位置，預設為目前的資料夾；不存在時自動建立 |
| `--overwrite` | 覆寫已經存在的 CSV；沒有加上時不會覆寫，也不會開始模擬 |
| `--stop-time 秒`、`--step 秒` | 改用其他結束時間或步長，可用分數，例如 `1/3` |
| `--solver 名稱` | 改用其他求解器：`euler`、`rk4`、`rk45`、`dop853`、`radau` |
| `--approve-code 指紋` | 同意執行自訂程式碼，見下方 |

這些選項都不會修改模型檔。

### CSV 的內容

- 每個示波器資料與記錄到工作區模組各輸出一個檔案，檔名是「模型檔名-模組名稱.csv」。各模組的記錄時刻可能不同，因此不合併。檔名不可使用的字元換成底線。
- 第一欄是時間（秒），其後依輸入埠的順序。欄名是「來源名稱 [單位]」；來源沒有指定單位時不顯示單位。向量與矩陣的每個元素各占一欄，例如 `向量(1)`、`矩陣(1,2)`，編號由 1 開始。
- 數值一律是 SI，並保留全部位數。布林寫成 0 與 1，列舉寫成名稱，無限大與 NaN 寫成 `inf` 與 `nan`。
- 名稱以 `=`、`+`、`-` 或 `@` 開頭時，前面會加上單引號，避免試算表當成公式執行。
- 編碼是帶有 BOM 的 UTF-8，Excel 可以直接開啟。用 Python 的 `open` 讀取時指定 `encoding="utf-8-sig"`。

模擬因發散等錯誤停止時，仍會輸出停止前的資料。以 Ctrl+C 中斷時不輸出。

### 執行含有自訂程式碼的檔案

未經同意時，`run` 會拒絕執行。先檢視全文：

```bash
labcontrol check tank.lcmodel --show-code
```

確認可信後，把最後顯示的 `--approve-code` 與指紋加到 `run` 指令。指紋由程式碼的內容算出，因此程式碼改變後須重新檢視；改名或調整其他參數不影響。`check` 不會執行程式碼。

### 結束代碼

供批次檔判斷結果：

| 代碼 | 意義 |
|---|---|
| 0 | 完成；`check` 沒有發現錯誤（可能有警告） |
| 1 | `check` 發現錯誤，模型不能模擬 |
| 2 | 檔案無法開啟、選項錯誤，或模擬中途停止 |
| 130 | 以 Ctrl+C 中斷 |

## 外掛模組

外掛是另外安裝的 Python 套件，可以增加模組種類。用 `pip install` 裝在同一個虛擬環境即可，不需要設定。目前可以載入並檢查外掛，外掛的模組可用於 Python 建立的模型與[命令列](#在命令列檢查與執行)；圖形介面還不能使用。

執行 `labcontrol info` 查看狀態：`[模組]` 列出各來源的模組數，`[停用]` 說明無法使用的外掛、原因與修正方式。某個外掛有問題時，其他外掛與程式仍可使用。

> 外掛安裝後擁有與 LabControl 相同的權限，沒有隔離保護。只安裝來源可信的外掛。

### 製作外掛

建立一個資料夾，放入兩個檔案。`my_blocks.py`：

```python
from labcontrol.core.block import Block
from labcontrol.core.spec import BlockSpec, ParamSpec, PortSpec


class Offset(Block):
    spec = BlockSpec(
        type_id="my_blocks.offset",
        label="偏移",
        category="數學",
        description="輸出 = 輸入 + 偏移量",
        inputs=(PortSpec("u", "輸入"),),
        outputs=(PortSpec("y", "輸出"),),
        params=(ParamSpec("offset", "偏移量", 0.0, tunable=True),),
    )

    def outputs(self, t, u, xc, xd):
        return (u[0] + self.params["offset"],)


BLOCKS = [Offset]
```

`pyproject.toml`：

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "my-blocks"
version = "0.1.0"

[project.entry-points."labcontrol.blocks"]
main = "my_blocks:BLOCKS"

[tool.setuptools]
py-modules = ["my_blocks"]
```

在該資料夾執行 `pip install -e .`，再執行 `labcontrol info`，應出現 `外掛「my-blocks：main」：1 個`。

類型代號（`type_id`）會寫入模型檔，發布後不要更改，也不可使用 `labcontrol.` 開頭。之後修改參數的名稱、意義或預設值時，提高 `BlockSpec` 的 `version` 並實作 `upgrade_params`，既有的模型檔才能繼續使用；埠不可改名。單位一律使用 SI。模組介面的完整規則見[架構文件](ARCHITECTURE.md#2-模組介面已實作)。

## 常見問題

| 情形 | 處理方式 |
|---|---|
| 顯示「沒有安裝圖形介面套件」 | 在專案目錄執行 `pip install -e ".[gui]"` |
| Linux 顯示「圖形介面套件無法載入」，原因是找不到 `libEGL.so.1` | Ubuntu 執行 `sudo apt install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1` |
| `labcontrol info` 顯示 `[停用]` | 依該行下方的「修正方式」處理；不需要該外掛時以 `pip uninstall` 移除 |
| 將輸出存成檔案後，中文變成 `\u5167` 這類代碼 | 系統編碼不支援中文；先設定環境變數 `PYTHONUTF8=1` 再執行 |

## 硬體安全

目前沒有任何硬體輸出功能。日後加入時，軟體的緊急停止按鈕**不能取代實體急停開關**；會動作或通電的設備都必須另外裝設可直接切斷動力的實體急停。
