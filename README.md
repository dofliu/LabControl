# LabControl

用於科學運算、模型建立、控制系統設計與計算模擬的 Python 桌面軟體。目標是用同一個模型走完：建模 → 模擬分析 → 控制設計 → 接硬體執行 → 實測比對。

> **目前版本 0.4.0，仍在開發初期。硬體功能都尚未實機驗證**，包含以序列埠連接 Arduino 與 ESP32 的功能；只以模擬裝置、虛擬序列埠和模擬的韌體測試過。

目前可以：

- **不寫程式建立模型**：由模組面板拖放、連接並修改參數，可以復原與重做、複製、收成多層的子系統，並存入自己的模組庫重複使用。
- **執行與檢查**：即時波形、暫停與單步、在連線旁顯示數值的探針、條件成立時暫停的斷點；模型的問題可以點選後跳到該模組。
- **操作面板**：滑桿、儀表、2D 機構動畫等元件，執行中調整參數；可自由擺放並存檔。
- **控制器在環**：電腦模擬受控體，由 Arduino 或 ESP32 計算控制器，確認燒錄的程式和模擬相同（尚未實機驗證）。
- **工作區**：把模擬結果存成具名的變數，換算單位、對時間或另一個變數畫圖，並存成檔案。
- **Python 主控台**：在另一個程序執行 Python 程式與腳本，和工作區交換變數；程式卡住時可以中斷，不影響本軟體。
- **匯入量測資料**：讀取 CSV 等文字檔，辨識編碼、單位與時間，並指出有問題的行；可以用精靈預覽與設定，不必寫程式。
- **線性代數**：聯立方程式、最小平方、特徵值與矩陣分解，單位隨計算推導，並提示不可靠的結果；可以直接輸入矩陣，在工作區視窗操作，並顯示對應的 Python 程式。
- **曲線擬合**：多項式、由多個變數估計係數（例如質量與阻尼），或自訂的算式（例如時間常數），列出信賴區間並檢查算式是否適合，也可以把其他讀值換算成結果與區間；可以在工作區視窗操作，並顯示對應的 Python 程式。
- **內插與時間對齊**：由校正表換算讀值，或把取樣時刻不同的紀錄換到相同的時刻，或只取出一段時間，不外插；都可以在工作區視窗操作，並顯示對應的 Python 程式。
- **常微分方程式**：由算式計算單擺、電路與水槽等隨時間的變化，單位自動換算，並確認結果的誤差符合要求；可以在工作區視窗輸入方程式、修改參數後重新計算，並顯示對應的 Python 程式。
- **最佳化**：在參數的範圍內找出最輕的尺寸、最大的功率等，可以加上限制條件，並提示可能不是唯一或最好的結果；可以在工作區視窗操作，並顯示對應的 Python 程式。
- **濾波器設計**：設計低通、高通、帶通與帶拒濾波器，檢查頻率響應、延遲與穩定性，用於量測資料，並可把相同的濾波器加入方塊圖；可以在工作區視窗操作，並顯示對應的 Python 程式。
- **訊號處理模組**：在模型中使用濾波器、移動平均、RMS 與峰值，執行中可以調整濾波器的截止頻率；濾波器與移動平均可以轉成控制板的程式（尚未實機驗證）。
- **頻譜分析**：找出訊號中的頻率、振幅與相位，計算雜訊的功率頻譜密度、RMS 與峰值；可以在工作區視窗操作，並顯示對應的 Python 程式。
- **線性系統**：由轉移函數、零點與極點或狀態空間建立系統，檢查極點、零點、穩定性與穩態增益，並互相轉換；目前只能以 Python 使用。
- **系統的組合**：串聯、並聯與回授，檢查可控制性與可觀測性，並移除相消的部分；移除不穩定的部分時提醒；目前只能以 Python 使用。
- **讀取影片**：逐格取得影像與時刻，慢動作影片須指定拍攝時的影格率。
- **影片量測**：由影片中的顏色標記量測角度或位置，並列出誤差範圍；由指示燈找出命令的時刻。找不到標記的影格是缺值，不猜測。可以在工作區視窗以滑鼠選取標記與轉軸，並顯示對應的 Python 程式；尚未以實際拍攝的影片確認。
- **誤差比對**：對齊模擬與量測的時間，計算 RMSE、最大誤差與穩態誤差，可以尋找兩者的延遲，並在分不出來時說明原因；可以在工作區視窗操作，並顯示對應的 Python 程式。
- **速度、延遲與死區**：由量測的位置與命令（或指示燈）估計伺服機等定位機構的參數，並列出不確定度；可以在工作區視窗操作，並顯示對應的 Python 程式；尚未以實際的量測確認。
- **Python 與命令列**：用 Python 建立並執行模型，或在命令列執行模型檔並輸出 CSV。

內建 7 個訊號源、6 個數學、5 個邏輯與路由、3 個連續動態、3 個離散動態、3 個非線性、3 個輸出模組、PID 控制器、6 個訊號處理模組、位置伺服與自訂 Python 函數，另有 6 個硬體 I/O 模組（可以使用模擬值、模擬裝置或控制板，尚未實機驗證）。

連接裝置後輸出預設關閉，須按「啟用輸出」才會送出命令，使用控制板時還須確認各輸出的限制；視窗上方隨時有緊急停止按鈕。它**不能取代實體急停**。

## 安裝

需要 Python 3.12 以上。

```bash
git clone https://github.com/dofliu/LabControl.git
cd LabControl
python -m venv .venv
```

啟用虛擬環境：Windows 執行 `.venv\Scripts\activate`，Linux 或 macOS 執行 `source .venv/bin/activate`。接著安裝：

```bash
pip install -e ".[gui]"
```

不需要圖形介面時改用 `pip install -e .`。序列埠驅動另外需要 pyserial，以 `pip install -e ".[gui,serial]"` 安裝；讀取影片另外需要 PyAV，在方括號中加上 `video`。沒有安裝時其他功能不受影響。以 `git pull` 更新後，再執行一次安裝指令。

## 使用

```bash
labcontrol          # 開啟圖形介面
labcontrol gui 模型檔      # 開啟圖形介面並載入模型檔
labcontrol info     # 顯示版本、套件安裝情形與外掛狀態
labcontrol check 模型檔    # 檢查模型檔
labcontrol run 模型檔      # 執行模型檔，輸出 CSV
labcontrol run 模型檔 --controller 子系統 --board COM3  # 由控制板計算控制器，尚未實機驗證；加上 --realtime 可量測週期
labcontrol controller 模型檔 子系統  # 把控制器轉成 C++（可和韌體一起燒錄，尚未實機驗證）
labcontrol devices  # 列出序列埠，不會連線
labcontrol library  # 列出使用者模組庫（存成檔案、可重複使用的子系統）
```

第一次使用時，先照使用說明[建立第一個模型](docs/USER_GUIDE.md#建立第一個模型)。七個可直接執行的範例中，質量－彈簧－阻尼與直流馬達速度控制附有操作面板，開啟後就能拖動滑桿並看到曲線改變。另有兩組 CSV，用來練習[振動分析與感測器校正](examples/README.md#匯入資料並分析)。說明見 [examples/](examples/README.md)。

## 文件

| 文件 | 內容 |
|---|---|
| [docs/BLUEPRINT.md](docs/BLUEPRINT.md) | 功能範圍、優先級、里程碑與安全規則 |
| [ROADMAP.md](ROADMAP.md) | 工作清單與目前進度 |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | 使用說明 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架構、規格與套件選擇 |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | 和控制板的通訊協定（尚未實機驗證） |
| [docs/FIRMWARE.md](docs/FIRMWARE.md) | Arduino 與 ESP32 韌體的燒錄與腳位（尚未實機驗證） |
| [docs/hw_tests/](docs/hw_tests/README.md) | 由使用者執行的實機測試與結果（目前還沒有結果） |
| [docs/MODULES.md](docs/MODULES.md) | 模組目錄與驗證情形 |
| [訊號源](docs/blocks/sources.md)、[數學](docs/blocks/math.md)、[邏輯與路由](docs/blocks/logic.md)、[連續動態](docs/blocks/continuous.md)、[離散動態](docs/blocks/discrete.md)、[非線性](docs/blocks/nonlinear.md)、[輸出](docs/blocks/output.md)、[控制器](docs/blocks/control.md)、[訊號處理](docs/blocks/signal.md)、[致動](docs/blocks/actuators.md)、[自訂](docs/blocks/custom.md)、[硬體 I/O](docs/blocks/hardware.md)、[子系統](docs/blocks/subsystem.md) | 各模組的公式、參數與例子 |
| [docs/TESTING.md](docs/TESTING.md) | 測試方法 |
| [docs/DEVLOG.md](docs/DEVLOG.md) | 開發紀錄 |

## 授權

尚未決定。第三方套件的授權列在 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 第 9 節。
