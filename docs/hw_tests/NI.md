# NI-DAQmx 驅動的測試

在安裝 NI 原廠驅動的電腦，確認「NI 擷取裝置」能查詢通道、逐點讀取與連續擷取。**不需要硬體也可以先做第一部分**：使用原廠驅動的模擬裝置。

> **還沒有在任何安裝原廠驅動的電腦執行過。** 開發時只用替身測試，因此第一部分的結果就很有用，請把輸出的文字或結果檔提供給開發者。

這個測試只讀取，不輸出。輸出與看門狗的測試程序還沒有完成（M7-10c），在那之前不要用 NI 裝置的輸出控制會動作的設備。

## 準備

1. 由 [NI 的網站](https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html)安裝 NI-DAQmx。它是閉源軟體，依 NI 的授權條款使用。
2. 在專案目錄執行 `pip install -e ".[gui,ni]"`。
3. 執行 `labcontrol info`，應該看到「[驅動] NI 擷取裝置」。出現「[停用]」時依說明處理。

## 第一部分：原廠驅動的模擬裝置

1. 開啟 NI MAX，在「Devices and Interfaces」按右鍵選「Create New」，再選「Simulated NI-DAQmx Device or Modular Instrument」，任選一個有類比輸入的型號。
2. 執行 `python tools/hw_check/ni_daqmx.py`，列出裝置的名稱。
3. 執行 `python tools/hw_check/ni_daqmx.py --device Dev1 --output ni-simulated.json`，約需 20 秒。

結果標示為模擬，**不能當成實機驗證**，不可放進 `results/`。

## 第二部分：實際的裝置

不需要接線，輸入懸空時讀值沒有意義，但不影響這個測試。已經有接線時，先確認電壓在裝置手冊的範圍內。

1. 執行 `python tools/hw_check/ni_daqmx.py --device Dev1`，填寫型號與測試人員。
2. 結果檔存到 `docs/hw_tests/results/`。

這只確認通訊、取樣率與錯誤的處理，**不確認電壓的準確度**；準確度須以已知的電壓另外核對。

## 檢查的項目

| 項目 | 通過的條件 |
|---|---|
| 向驅動查詢通道 | 一律通過；請自行和 NI MAX 或手冊核對通道數與範圍 |
| 逐點讀取 | 50 次都得到有限的數值 |
| 同時使用時說明原因 | 第二個連線被拒絕，並指出正在使用 |
| 連續擷取 | 取得全部的資料，經過的時間和取樣率相符（2%，另加 1 秒） |
| 擷取之後逐點讀取 | 同逐點讀取 |
| 太久沒有取回時發現遺失 | 停止取回 10 秒後，指出取樣遺失 |

沒有取樣時脈的裝置只做前三項。單端與差動以 `--wiring` 選擇，須和實際的接線相同。
