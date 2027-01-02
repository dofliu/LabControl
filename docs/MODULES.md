# 模組目錄

狀態有三種：

- **未開始**、**開發中**：還不能使用，不會出現在模組庫。
- **完成**：符合藍圖第 6 節的全部完成定義，包含存檔再載入後模擬結果相同（`test_modelfile.py`）。

首批 32 個、3 個座標轉換、6 個訊號處理、3 個控制設計、雜訊、10 個感測與致動、15 個機械、6 個電路、5 個馬達與驅動器、4 個流體、3 個氣壓、4 個熱元件，以及 9 個硬體 I/O 模組都已完成，都列在主視窗「方塊圖」的模組面板（`test_catalog.py`、`test_palette.py`），名稱與參數都可以在方塊圖修改（`test_block_dialog.py`），完成的模型可以由介面存檔（`test_model_files.py`）。

位置伺服的參數可以由[元件規格庫](USER_GUIDE.md#元件規格庫)填入 SG90 的資料手冊數值（`test_partlibrary.py`、`test_parts_gui.py`，M6-11a、M6-11b，沒有和實體比對）；選取模組後按 Ctrl+K 開啟。其他模組還沒有內建的元件，可以加入自己的。

任何模組的數值、整數與選項參數都可以用[參數掃描](USER_GUIDE.md#參數掃描)重複模擬並取得指標（`test_sweep.py`、`test_sweep_gui.py`，M6-12a、M6-12c），在工作區視窗按「參數掃描」開啟。

單一數值的參數可以再加上公差，以[公差分析](USER_GUIDE.md#公差分析)估計合格的比例與影響最大的參數（`test_tolerance.py`、`test_sweep_gui.py`，M6-12b、M6-12c）。

檢查模型時由參數推導訊號的單位，用於檢查，也顯示在波形圖、CSV、工作區與面板（M6-2a、M6-2b）；規則寫在各模組的說明，測試在 `test_signalunits.py` 與 `test_derived_units.py`。訊號源、初始值與上下限可以用 °C 輸入。轉移函數、狀態空間、狀態估計、二階區段濾波器與自訂 Python 函數不推導輸出。

## 基本模組

雜訊、座標轉換、訊號處理、感測與致動、機械、電氣與馬達、流體與熱、離散狀態空間、狀態回授與狀態估計以外的模組是 M1 的首批模組。狀態估計可以用於觀測器與卡爾曼濾波，狀態回授可以用於極點配置與 LQR。

| 類別 | 名稱 | 狀態 | 測試 | 實機驗證 | 工作項目 |
|---|---|---|---|---|---|
| 訊號源 | [常數](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [步階](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [斜坡](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [正弦](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [方波](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [脈衝](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [時鐘](blocks/sources.md) | 完成 | `test_sources.py` | 不適用 | M1-6 |
| 訊號源 | [雜訊](blocks/sources.md) | 完成 | `test_sensors.py` | 不適用 | M6-9a |
| 數學 | [加減](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [乘除](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [增益](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [絕對值](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [最大最小](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [數學函數](blocks/math.md) | 完成 | `test_math_ops.py` | 不適用 | M1-7 |
| 數學 | [座標旋轉](blocks/transforms.md) | 完成 | `test_transforms.py`、`test_controller_code.py` | 不適用 | M6-6c |
| 數學 | [三相轉 d-q](blocks/transforms.md) | 完成 | `test_transforms.py`、`test_controller_code.py` | 不適用 | M6-6c |
| 數學 | [d-q 轉三相](blocks/transforms.md) | 完成 | `test_transforms.py`、`test_controller_code.py` | 不適用 | M6-6c |
| 邏輯與路由 | [比較](blocks/logic.md) | 完成 | `test_logic.py` | 不適用 | M1-8 |
| 邏輯與路由 | [邏輯](blocks/logic.md) | 完成 | `test_logic.py` | 不適用 | M1-8 |
| 邏輯與路由 | [切換開關](blocks/logic.md) | 完成 | `test_logic.py` | 不適用 | M1-8 |
| 邏輯與路由 | [合併](blocks/logic.md) | 完成 | `test_logic.py` | 不適用 | M1-8 |
| 邏輯與路由 | [分解](blocks/logic.md) | 完成 | `test_logic.py` | 不適用 | M1-8 |
| 連續動態 | [積分](blocks/continuous.md) | 完成 | `test_continuous.py` | 不適用 | M1-9 |
| 連續動態 | [轉移函數](blocks/continuous.md) | 完成 | `test_continuous.py` | 不適用 | M1-9 |
| 連續動態 | [狀態空間](blocks/continuous.md) | 完成 | `test_continuous.py` | 不適用 | M1-9 |
| 離散動態 | [單位延遲](blocks/discrete.md) | 完成 | `test_discrete.py` | 不適用 | M1-10 |
| 離散動態 | [零階保持](blocks/discrete.md) | 完成 | `test_discrete.py` | 不適用 | M1-10 |
| 離散動態 | [離散轉移函數](blocks/discrete.md) | 完成 | `test_discrete.py` | 不適用 | M1-10 |
| 離散動態 | [離散狀態空間](blocks/discrete.md) | 完成 | `test_control_design.py` | 不適用 | M5-11a |
| 非線性與查表 | [飽和](blocks/nonlinear.md) | 完成 | `test_nonlinear.py` | 不適用 | M1-11 |
| 非線性與查表 | [死區](blocks/nonlinear.md) | 完成 | `test_nonlinear.py` | 不適用 | M1-11 |
| 非線性與查表 | [遲滯](blocks/nonlinear.md) | 完成 | `test_nonlinear.py` | 不適用 | M1-11 |
| 輸出與顯示 | [示波器資料](blocks/output.md) | 完成 | `test_output.py` | 不適用 | M1-12 |
| 輸出與顯示 | [終端](blocks/output.md) | 完成 | `test_output.py` | 不適用 | M1-12 |
| 輸出與顯示 | [記錄到工作區](blocks/output.md) | 完成 | `test_output.py` | 不適用 | M1-12 |
| 控制器 | [PID](blocks/control.md) | 完成 | `test_control.py` | 不適用 | M1-14 |
| 控制器 | [狀態回授](blocks/control.md) | 完成 | `test_control_design.py` | 不適用 | M5-11a |
| 控制器 | [狀態估計](blocks/control.md) | 完成 | `test_control_design.py` | 不適用 | M5-11a |
| 訊號處理 | [濾波器](blocks/signal.md) | 完成 | `test_signal_processing.py`、`test_controller_code.py` | 不適用 | M4-10a、M4-10b |
| 訊號處理 | [二階區段濾波器](blocks/signal.md) | 完成 | `test_signal_processing.py`、`test_controller_code.py` | 不適用 | M4-10a、M4-10b |
| 訊號處理 | [FIR 濾波器](blocks/signal.md) | 完成 | `test_signal_processing.py`、`test_controller_code.py` | 不適用 | M4-10a、M4-10b |
| 訊號處理 | [移動平均](blocks/signal.md) | 完成 | `test_signal_processing.py`、`test_controller_code.py` | 不適用 | M4-10a、M4-10b |
| 訊號處理 | [RMS](blocks/signal.md) | 完成 | `test_signal_processing.py` | 不適用 | M4-10a |
| 訊號處理 | [峰值](blocks/signal.md) | 完成 | `test_signal_processing.py` | 不適用 | M4-10a |
| 感測與致動 | [位置伺服](blocks/actuators.md) | 完成 | `test_actuators.py` | 尚未和實體比對 | R3-5、M6-10 |
| 感測與致動 | [感測器特性](blocks/sensors.md) | 完成 | `test_sensors.py` | 尚未和實體比對 | M6-9a |
| 感測與致動 | [編碼器](blocks/encoder.md) | 完成 | `test_encoder.py` | 尚未和實體比對 | M6-9b |
| 感測與致動 | [編碼器換算](blocks/encoder.md) | 完成 | `test_encoder.py`、`test_controller_code.py`、`test_firmware.py` | 尚未和實體比對 | M6-9b、M7-6c |
| 感測與致動 | [平面 IMU](blocks/imu.md) | 完成 | `test_imu.py` | 尚未和實體比對 | M6-9b-2 |
| 感測與致動 | [線性傳送器](blocks/transducers.md) | 完成 | `test_transducers.py` | 尚未和實體比對 | M6-9c |
| 感測與致動 | [類比換算](blocks/transducers.md) | 完成 | `test_transducers.py`、`test_controller_code.py` | 尚未和實體比對 | M6-9c |
| 感測與致動 | [荷重元](blocks/transducers.md) | 完成 | `test_transducers.py` | 尚未和實體比對 | M6-9c |
| 感測與致動 | [電阻溫度計](blocks/transducers.md) | 完成 | `test_transducers.py` | 尚未和實體比對 | M6-9c |
| 感測與致動 | [測溫換算](blocks/transducers.md) | 完成 | `test_transducers.py` | 尚未和實體比對 | M6-9c |
| 機械 | [質量](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3a、M6-3c |
| 機械 | [慣量](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3a、M6-3c |
| 機械 | [彈簧](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [扭轉彈簧](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [阻尼](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [旋轉阻尼](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [行程擋塊](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [角度擋塊](blocks/mechanical.md) | 完成 | `test_mechanical.py` | 尚未和實體比對 | M6-3b |
| 機械 | [齒輪](blocks/transmission.md) | 完成 | `test_transmission.py` | 尚未和實體比對 | M6-4a |
| 機械 | [皮帶與鏈條](blocks/transmission.md) | 完成 | `test_transmission.py` | 尚未和實體比對 | M6-4a |
| 機械 | [齒條與皮帶滑台](blocks/transmission.md) | 完成 | `test_transmission.py` | 尚未和實體比對 | M6-4a |
| 機械 | [螺桿](blocks/transmission.md) | 完成 | `test_transmission.py` | 尚未和實體比對 | M6-4a |
| 機械 | [滑塊曲柄](blocks/linkage.md) | 完成 | `test_linkage.py` | 尚未和實體比對 | M6-4c |
| 機械 | [單擺](blocks/pendulum.md) | 完成 | `test_pendulum.py` | 尚未和實體比對 | M6-4b |
| 機械 | [滑車與單擺](blocks/pendulum.md) | 完成 | `test_pendulum.py` | 尚未和實體比對 | M6-4b |
| 電氣與馬達 | [電阻](blocks/electrical.md) | 完成 | `test_electrical.py` | 尚未和實體比對 | M6-5a |
| 電氣與馬達 | [電感](blocks/electrical.md) | 完成 | `test_electrical.py` | 尚未和實體比對 | M6-5a |
| 電氣與馬達 | [串聯的電阻與電感](blocks/electrical.md) | 完成 | `test_electrical.py` | 尚未和實體比對 | M6-5a |
| 電氣與馬達 | [電容](blocks/electrical.md) | 完成 | `test_electrical.py` | 尚未和實體比對 | M6-5a |
| 電氣與馬達 | [有內阻的電源](blocks/electrical.md) | 完成 | `test_electrical.py` | 尚未和實體比對 | M6-5a |
| 電氣與馬達 | [H 橋](blocks/electrical.md) | 完成 | `test_h_bridge.py` | 尚未和實體比對 | M6-5b |
| 電氣與馬達 | [直流馬達](blocks/motors.md) | 完成 | `test_motors.py` | 尚未和實體比對 | M6-6a |
| 電氣與馬達 | [步進馬達](blocks/motors.md) | 完成 | `test_stepper.py` | 尚未和實體比對 | M6-6b |
| 電氣與馬達 | [步進馬達（線圈）](blocks/motors.md) | 完成 | `test_stepper_winding.py` | 尚未和實體比對 | M6-6d |
| 電氣與馬達 | [步進馬達驅動器](blocks/motors.md) | 完成 | `test_stepper_winding.py` | 尚未和實體比對 | M6-6d |
| 電氣與馬達 | [永磁同步馬達](blocks/motors.md) | 完成 | `test_pmsm.py` | 尚未和實體比對 | M6-6c |
| 流體與熱 | [水槽](blocks/fluid.md) | 完成 | `test_fluid.py` | 尚未和實體比對 | M6-7a |
| 流體與熱 | [管路](blocks/fluid.md) | 完成 | `test_fluid.py` | 尚未和實體比對 | M6-7a |
| 流體與熱 | [閥與孔口](blocks/fluid.md) | 完成 | `test_fluid.py` | 尚未和實體比對 | M6-7a |
| 流體與熱 | [泵](blocks/fluid.md) | 完成 | `test_fluid.py` | 尚未和實體比對 | M6-7b、M6-7d |
| 流體與熱 | [氣壓缸](blocks/pneumatic.md) | 完成 | `test_pneumatic.py` | 尚未和實體比對 | M6-7c |
| 流體與熱 | [氣壓閥](blocks/pneumatic.md) | 完成 | `test_pneumatic.py` | 尚未和實體比對 | M6-7c |
| 流體與熱 | [方向閥](blocks/pneumatic.md) | 完成 | `test_pneumatic.py` | 尚未和實體比對 | M6-7c |
| 流體與熱 | [熱容](blocks/thermal.md) | 完成 | `test_thermal.py` | 尚未和實體比對 | M6-8 |
| 流體與熱 | [熱阻](blocks/thermal.md) | 完成 | `test_thermal.py` | 尚未和實體比對 | M6-8 |
| 流體與熱 | [對流與輻射](blocks/thermal.md) | 完成 | `test_thermal.py` | 尚未和實體比對 | M6-8 |
| 流體與熱 | [加熱器](blocks/thermal.md) | 完成 | `test_thermal.py` | 尚未和實體比對 | M6-8 |
| 自訂 | [Python 函數](blocks/custom.md) | 完成 | `test_custom.py` | 不適用 | M1-15 |

## 硬體 I/O 模組

沒有連接裝置時使用模擬值。圖形介面可以連接模擬裝置或控制板，見[使用說明](USER_GUIDE.md#連接裝置)；控制板尚未實機驗證。

| 類別 | 名稱 | 狀態 | 測試 | 實機驗證 | 工作項目 |
|---|---|---|---|---|---|
| 硬體 I/O | [類比輸入](blocks/hardware.md) | 完成 | `test_hardware.py` | 尚未實機驗證 | M7a-4 |
| 硬體 I/O | [類比輸出](blocks/hardware.md) | 完成 | `test_hardware.py` | 尚未實機驗證 | M7a-4 |
| 硬體 I/O | [數值輸入](blocks/hardware.md) | 完成 | `test_value_io.py` | 尚未實機驗證 | M7-2 |
| 硬體 I/O | [數值輸出](blocks/hardware.md) | 完成 | `test_value_io.py` | 尚未實機驗證 | M7-2 |
| 硬體 I/O | [數位輸入](blocks/hardware.md) | 完成 | `test_hardware.py` | 尚未實機驗證 | M7a-4 |
| 硬體 I/O | [數位輸出](blocks/hardware.md) | 完成 | `test_hardware.py` | 尚未實機驗證 | M7a-4 |
| 硬體 I/O | [PWM 輸出](blocks/hardware.md) | 完成 | `test_hardware.py` | 尚未實機驗證 | M7a-4 |
| 硬體 I/O | [伺服輸出](blocks/hardware.md) | 完成 | `test_hardware.py`、`test_firmware.py` | 尚未實機驗證 | R3-6 |
| 硬體 I/O | [計數輸入](blocks/hardware.md) | 完成 | `test_counter.py`、`test_firmware.py` | 尚未實機驗證；Uno 只在 simavr 中執行過，ESP32 的硬體計數只編譯過 | M7-6a、M7-6b |

## 子系統

屬於模型的結構，不在模組庫中註冊，另外列在模組面板的最後。

| 名稱 | 狀態 | 測試 | 實機驗證 | 工作項目 |
|---|---|---|---|---|
| [子系統](blocks/subsystem.md) | 完成 | `test_subsystem.py`、`test_levels.py`、`test_subsystem_view.py` | 不適用 | M3-7、M3-8 |
| [子系統輸入](blocks/subsystem.md) | 完成 | `test_subsystem.py`、`test_levels.py`、`test_subsystem_view.py` | 不適用 | M3-7、M3-8 |
| [子系統輸出](blocks/subsystem.md) | 完成 | `test_subsystem.py`、`test_levels.py`、`test_subsystem_view.py` | 不適用 | M3-7、M3-8 |

## 使用者模組庫

子系統可以存成模組檔並在其他模型重複使用（`test_userlibrary.py`、`test_library_view.py`，M3-9a、M3-9b）。已列在模組面板，可以存入、拖放與更新。操作方式見[使用說明](USER_GUIDE.md#使用者模組庫)。

## 面板元件

在主視窗的「操作面板」加入，可綁定模型的參數與訊號（`test_binding.py`、`test_panel.py`、`test_item_dialog.py`、`test_panel_view.py`），也可由方塊圖的模組或連線加入（`test_panel_from_diagram.py`），並可修改、複製、調整位置與大小及復原（`test_layout.py`、`test_panel_editor.py`）。面板可存成 `.lcpanel` 檔（`test_panelfile.py`、`test_panel_files.py`）。兩個範例附有面板（`test_example_panels.py`）。操作方式見[使用說明](USER_GUIDE.md#操作面板)。

| 名稱 | 狀態 | 測試 | 工作項目 |
|---|---|---|---|
| 旋鈕、滑桿、按鈕、開關、數值輸入、下拉選單 | 完成，已用於主視窗 | `test_controls.py` | M2-5 |
| 指示燈、儀表、液位、數值顯示 | 完成，已用於主視窗 | `test_displays.py` | M2-6 |
| 機構動畫 | 完成，已用於主視窗 | `test_animation.py`、`test_drawing.py`、`test_expression.py` | M2-10 |
| 波形圖 | 完成，已用於主視窗 | `test_waveform.py` | M2-4 |

## 運算工作台

不是模組庫的模組。除非另外註明，都可以在圖形介面或 Python 使用。

| 名稱 | 狀態 | 測試 | 工作項目 |
|---|---|---|---|
| [工作區](USER_GUIDE.md#工作區)：變數、存檔、由模擬結果取得，直接輸入或貼上數值 | 完成 | `test_workspace.py`、`test_workspace_gui.py`、`test_linear_gui.py` | M4-1、M4-3a、M4-11f |
| [繪圖](USER_GUIDE.md#在圖形介面操作工作區)：變數對時間、編號或另一個變數 | 完成 | `test_curves.py`、`test_workspace_gui.py` | M4-3a |
| [資料匯入](USER_GUIDE.md#匯入資料)：CSV 等文字檔、單位、缺值與時間的檢查，以及匯入精靈 | 完成 | `test_importing.py`、`test_import_gui.py` | M4-2、M4-3b |
| [主控台](USER_GUIDE.md#使用主控台)：在獨立的程序執行 Python 與腳本，可以中斷，和工作區交換變數 | 完成；Windows 尚未測試 | `test_console.py`、`test_console_gui.py` | M4-4a、M4-4b |
| [線性代數](USER_GUIDE.md#線性代數)：聯立方程式、最小平方、特徵值、LU、QR、Cholesky、SVD，並提示條件數不佳的問題 | 完成，可由工作區視窗或 Python 使用 | `test_linear.py`、`test_linear_gui.py` | M4-5、M4-11f |
| [曲線擬合](USER_GUIDE.md#曲線擬合)：多項式、多個變數的線性組合與自訂的算式，信賴區間、殘差、擬合優度與預測 | 完成，可由工作區視窗或 Python 使用；多個變數的 `predict` 只能以 Python 使用 | `test_fitting.py`、`test_expression_fitting.py`、`test_expression.py`、`test_fit_gui.py`、`test_table_gui.py` | M4-6a、M4-6b、M4-11c、M4-11e |
| [內插與時間對齊](USER_GUIDE.md#內插與時間對齊)：線性、保形三次、三次樣條與沿用前值，不同時刻的時間序列換到相同的時刻，或只取出一段時間 | 完成，可由工作區視窗或 Python 使用 | `test_interpolation.py`、`test_time_gui.py`、`test_table_gui.py` | M4-6c、M4-11d、M4-11e |
| [常微分方程式](USER_GUIDE.md#常微分方程式)：由算式定義的聯立方程式與初始值，單位換算與檢查，誤差估計，自動處理僵硬的方程式 | 完成，可由工作區視窗或 Python 使用 | `test_ode.py`、`test_ode_gui.py` | M4-7a、M4-11g |
| [最佳化](USER_GUIDE.md#最佳化)：在參數的範圍內求算式的最小或最大值，等式與不等式的限制條件，自動由多個位置開始 | 完成，可由工作區視窗或 Python 使用 | `test_optimization.py`、`test_optimize_gui.py` | M4-7b、M4-11h |
| [濾波器設計](USER_GUIDE.md#濾波器設計)：低通、高通、帶通與帶拒的 IIR 與 FIR，頻率響應、群延遲與穩定性，並可用於時間序列 | 完成，可由工作區視窗或 Python 使用，並可加入方塊圖；另有[模組](blocks/signal.md)可用於模擬 | `test_filters.py`、`test_filter_gui.py` | M4-8、M4-11b |
| [頻譜分析](USER_GUIDE.md#頻譜分析)：振幅頻譜、功率頻譜密度、找出弦波成分、RMS 與峰值 | 完成，可由工作區視窗或 Python 使用；RMS 與峰值另有[模組](blocks/signal.md)可用於模擬 | `test_spectrum.py`、`test_spectrum_gui.py` | M4-9、M4-11a |
| [線性系統](USER_GUIDE.md#線性系統)：轉移函數、零點與極點、狀態空間的建立與互相轉換，極點、零點、穩定性與穩態增益，連續與離散 | 完成，工作區視窗的「建立系統」與「轉換寫法」，並可加入方塊圖 | `test_systems.py`、`test_conversion.py`、`test_convert_gui.py`、`test_namedsystem.py`、`test_system_gui.py`、`test_place_system_gui.py` | M5-1、M5-13a、M5-13f-2、M5-13f-3 |
| [系統的組合](USER_GUIDE.md#系統的組合)：串聯、並聯與回授，可控制性與可觀測性，移除相消的部分（最小實現），連續與離散 | 完成，工作區視窗的「組合系統」 | `test_interconnection.py`、`test_compose_gui.py` | M5-2、M5-13d-2 |
| [模型的線性化](USER_GUIDE.md#模型的線性化)：由方塊圖求 A、B、C、D，尋找平衡點與達到指定輸出所需的輸入，連續或單一取樣率的離散模型 | 完成，工作區視窗的「模型線性化」 | `test_linearization.py`、`test_linearize_gui.py` | M5-3、M5-13d-1 |
| [頻域分析](USER_GUIDE.md#頻域分析)：頻率響應（波德圖）、奈奎斯特圖與圈數、增益裕度、相位裕度、延遲裕度、和 -1 的最短距離、頻寬，連續與離散 | 完成，工作區視窗的「頻域分析」 | `test_frequency.py`、`test_frequency_gui.py` | M5-4、M5-13b |
| [時域分析](USER_GUIDE.md#時域分析)：步階與脈衝響應、上升時間、超越量、安定時間、穩態誤差與誤差常數，連續與離散；也可由模擬或量測的時間序列求得，沒有穩定值時說明原因 | 完成，工作區視窗的「時域分析」。時間序列只以模擬與產生的資料測試過，尚未以實際的量測確認 | `test_timeresponse.py`、`test_time_response_gui.py` | M5-5、M5-13c |
| [根軌跡](USER_GUIDE.md#根軌跡)：增益改變時的閉迴路極點、分離點、和虛軸或單位圓的交點、穩定的增益範圍、漸近線，以及由位置求增益，連續與離散 | 完成，工作區視窗的「根軌跡」 | `test_rootlocus.py`、`test_root_locus_gui.py` | M5-6、M5-13e |
| [離散化](USER_GUIDE.md#離散化)：零階保持、雙線性（可指定對準的頻率）與匹配極零點，比較前後的頻率響應，取樣太慢時提醒 | 完成，工作區視窗的「離散化」 | `test_discretization.py`、`test_discretize_gui.py` | M5-7、M5-13f-1 |
| [PID 整定](USER_GUIDE.md#pid-整定)：由線性系統或步階響應求 P、PI、PD 與 PID 的增益，指定交越頻率或頻寬與相位裕度，包含延遲與離散執行；由步階響應估計一階加延遲的模型 | 完成，工作區視窗的「PID 整定」，來源可以是系統或紀錄，結果可加入或更新[模組](blocks/control.md)。步階響應只以產生的資料測試過，尚未以實際的量測確認 | `test_tuning.py`、`test_tuning_gui.py`、`test_tuning_record_gui.py`、`test_update_block_gui.py` | M5-8、M5-13g-1、M5-13g-2、M5-14d |
| [狀態回授](USER_GUIDE.md#狀態回授)：極點配置與 LQR，可以加上積分控制，命令的倍率、裕度與干擾的影響，連續與離散，一個或多個輸入 | 完成，工作區視窗的「狀態回授」，結果可加入或更新[模組](blocks/control.md) | `test_statefeedback.py`、`test_state_feedback_gui.py`、`test_update_block_gui.py` | M5-9、M5-13h-1、M5-14d |
| [狀態估計](USER_GUIDE.md#狀態估計)：觀測器與穩態的卡爾曼濾波，估計誤差的共變異數，連續雜訊的取樣換算，和狀態回授組成控制器後的裕度與干擾的影響，連續與離散，一個或多個量測 | 完成，工作區視窗的「狀態估計」，可以和狀態回授組合，結果可加入或更新[模組](blocks/control.md)。只以模擬的雜訊測試過，尚未以實際的量測確認 | `test_estimation.py`、`test_estimation_gui.py`、`test_update_block_gui.py` | M5-10、M5-13h-2、M5-14d |
| [系統識別](USER_GUIDE.md#系統識別)：由輸入與輸出的紀錄估計離散的轉移函數與狀態空間，列出係數、極點、穩態增益與頻率響應的標準差，換成連續系統，並以另一組資料檢查 | 完成，工作區視窗的「系統識別」可以使用多個輸入與輸出（狀態空間）。只以程式產生的資料測試過，尚未以實際的量測確認 | `test_identification.py`、`test_identify_gui.py` | M5-12、M5-13i |
| [讀取影片](USER_GUIDE.md#讀取影片)：逐格的影像與時刻，由使用者指定拍攝影格率 | 完成，由影片量測或 Python 使用；只以合成的影片測試過，需要選用套件 PyAV | `test_video.py` | R3-1、R3-10 |
| [影片量測](USER_GUIDE.md#影片量測)：追蹤顏色標記，換算角度或位置，由指示燈找出命令的時刻，並列出誤差範圍 | 完成，可由工作區視窗或 Python 使用；只以合成的影像與影片測試過，尚未以實際拍攝的影片確認 | `test_tracking.py`、`test_video_gui.py` | R3-2、R3-3 |
| [誤差比對](USER_GUIDE.md#誤差比對)：對齊模擬與量測的時間，RMSE、最大誤差、平均誤差與穩態誤差，並和量測的誤差範圍比較 | 完成，可由工作區視窗或 Python 使用；只以產生的資料與合成的影片測試過，尚未以實際的量測確認 | `test_comparison.py`、`test_compare_gui.py` | R3-4 |
| [速度、延遲與死區](USER_GUIDE.md#速度延遲與死區)：由量測的位置估計定位機構的速度上限、延遲與死區，並列出不確定度 | 完成，可由工作區視窗或 Python 使用；只以模擬、產生的資料與合成的影片測試過，尚未以實際的量測確認 | `test_positioning.py`、`test_positioning_gui.py` | R3-7a、R3-7b、R3-9 |

由匯入到繪圖的完整流程由 `test_workbench_examples.py` 驗收，見 [M4 驗收報告](reports/M4.md)。

## 後續模組

清單見藍圖第 4 節，進入對應里程碑時再逐項登錄。M6 的元件都已完成；介面的規格見 [ARCHITECTURE](ARCHITECTURE.md#物理元件的介面規格m6-實作)。

## 硬體驅動

| 名稱 | 狀態 | 測試 | 實機驗證 | 工作項目 |
|---|---|---|---|---|
| 模擬裝置 | 完成，可由圖形介面或 Python 操作 | `test_device.py`、`test_device_gui.py` | 不適用，沒有硬體 | M7a-1、M7a-8b |
| 序列埠控制板（`labcontrol.serial`） | 電腦端完成，可由圖形介面或 Python 操作 | `test_serial.py`、`test_drivers.py`、`test_board_gui.py`：虛擬序列埠與模擬的韌體，包含逾時、拔除、重新開機與看門狗 | **尚未實機驗證** | M7a-6、M7a-8c |
| 網路控制板 TCP、UDP（`labcontrol.tcp`、`labcontrol.udp`） | 完成，可連接 ESP32 的韌體 0.5.0 以上；沒有經過無線網路，**尚未實機驗證** | `test_network.py`、`test_network_gui.py`：本機的連線與模擬的韌體，包含遺失、重複、亂序、合併與分段、拒絕連線、中斷、沒有回應與看門狗 | **尚未實機驗證** | M7-7b |
| [MQTT 輸入](USER_GUIDE.md#由-mqtt-讀取感測器)（`labcontrol.mqtt`，`io/mqtt.py`） | 完成，只能讀取；需要選用套件 paho-mqtt；沒有使用過任何感測器 | `test_mqtt.py`、`test_mqtt_gui.py`：本機的代理伺服器（amqtt 與 Mosquitto），包含保留的舊訊息、太舊、格式錯誤、沒有資料、中斷、網路停住、帳號、權限與加密；`test_hw_check_mqtt_input.py`：和在電腦上執行的韌體 | **尚未實機驗證** | M7-8a、M7-8d |
| [網路控制板 MQTT](USER_GUIDE.md#經由-mqtt-連接控制板)（`labcontrol.mqtt_board`，`io/mqtt_board.py`） | 完成，可讀取與輸出，連接 ESP32 的韌體 0.6.0 以上；需要選用套件 paho-mqtt；沒有經過無線網路 | `test_mqtt_board.py`、`test_mqtt_board_gui.py`：本機的代理伺服器（amqtt 與 Mosquitto）和在電腦上執行的韌體，包含沒有裝置收到、重複、亂序、保留與過期的命令、代理伺服器停止與恢復、金鑰、帳號與權限；`test_hw_check_mqtt.py`：以實機測試程式 R1 與 R5 走完 | **尚未實機驗證** | M7-8b |
| [Modbus TCP 輸入](USER_GUIDE.md#由-modbus-讀取)（`labcontrol.modbus_tcp`，`io/modbus.py`） | 完成，只能讀取保持暫存器、輸入暫存器、線圈與離散輸入；不需要選用套件；沒有使用過任何 PLC 或 I/O 模組 | `test_modbus.py`、`test_modbus_gui.py`：手算的內容與本機的 pymodbus 伺服器，以及遲到、分段、錯誤的回應、裝置拒絕、逾時與中斷 | **尚未實機驗證** | M7-11a |
| [NI 擷取裝置](USER_GUIDE.md#ni-擷取裝置)（`labcontrol.nidaqmx`，`io/ni_daq.py`） | 完成，讀取類比電壓與數位輸入，類比可以連續擷取；[輸出](USER_GUIDE.md#ni-裝置的輸出)只用於看門狗能保護的通道；需要選用套件 nidaqmx 與 NI 的原廠驅動 | `test_ni_daq.py`、`test_ni_daq_output.py`、`test_ni_daq_gui.py`、`test_hw_check_ni.py`、`test_hw_check_ni_watchdog.py`：真正的 nidaqmx 套件在原廠驅動的替身上執行，包含取樣遺失、拔除、占用、滿刻度之外、看門狗與沒有原廠驅動；**沒有使用過原廠驅動** | **尚未實機驗證** | M7-10a、M7-10b、M7-10c |
| [遠端節點](USER_GUIDE.md#遠端節點)（`labcontrol node`，`io/node.py`） | 完成，把另一台電腦的裝置經由 TCP 或 UDP 提供出來，由上列的網路驅動連接；沒有經過實際的網路，也沒有在樹莓派執行過 | `test_node.py`、`test_network_gui.py`：兩個程序經由本機連線讀取、輸出、緊急停止、網路中斷與結束；經由虛擬序列埠連接模擬的韌體並強制結束節點；裝置逾時、拔除與驅動的缺陷 | **尚未實機驗證** | M7-7d |
| 控制板韌體：Arduino Uno、Nano | 完成並編譯成功 | `test_firmware.py`：核心和參考實作比對；Uno 的執行檔以 simavr 執行；Nano 只編譯過 | **尚未實機驗證** | M7a-7 |
| 控制板韌體：ESP32 | 完成並編譯成功 | `test_firmware.py`：核心和參考實作比對；操作腳位的程式只編譯過，沒有執行過 | **尚未實機驗證** | M7a-7 |

所有輸出都經過安全管理（`io/safety.py`，M7a-2，`test_safety.py`）；它只以模擬裝置測試過，尚未實機驗證。沒有看門狗的裝置只能讀取（M7-1）。依實際時間讀寫由軟即時執行負責（`engine/realtime.py`，M7a-3，`test_realtime.py`），同樣尚未實機驗證。

同一個模型可以[同時使用多個裝置](USER_GUIDE.md#同時使用多個裝置)（`io/safetygroup.py`，M7-5a，`test_safetygroup.py`），任何一個失敗時全部停用；可以在「連接裝置」加入與對應（M7-5b，`test_several_devices_gui.py`），尚未實機驗證。

類比與 PWM 通道可以套用[校正](USER_GUIDE.md#校正與工程單位換算)，以物理量讀寫並填寫限制（`io/calibration.py`，M7-3a，`test_calibration.py`），由「連接裝置」的「校正…」設定（M7-3b，`test_calibration_gui.py`）；尚未實機驗證。

驅動、位址、通道的對應與校正可以存成[裝置設定檔](USER_GUIDE.md#裝置設定檔)（`io/deviceconfig.py`，M7-4a，`test_deviceconfig.py`），由「裝置管理」編輯並在「連接裝置」選用（M7-4b，`test_device_manager.py`），也可以用 Python 與命令列；尚未實機驗證。

裝置可以用自己的時脈[連續擷取](USER_GUIDE.md#連續擷取)（`io/acquisition.py`，M7-9a，`test_acquisition.py`），可以設定觸發，由工作區的[擷取精靈](USER_GUIDE.md#使用擷取精靈)操作（`gui/acquire_dialog.py`，M7-9b，`test_acquire_gui.py`）；模擬裝置與 NI 擷取裝置支援，尚未實機驗證。

控制板的[通訊協定](PROTOCOL.md)（M7a-5，`test_protocol.py`）在電腦上與 Uno 的模擬器中測試過，尚未實機驗證，由序列埠驅動使用。網路使用的[身分驗證](PROTOCOL.md#9-身分驗證)（M7-7a，`test_authentication.py`）由網路驅動與 ESP32 的韌體使用（M7-7c，`test_wireless_firmware.py`）。

把子系統轉成控制板的 C++ 程式（M7a-10a，`test_controller_code.py`），可以轉換的模組見[使用說明](USER_GUIDE.md#產生控制器程式)，包含離散狀態空間、狀態回授與狀態估計（M5-11b），以及編碼器換算（M7-6c）。韌體可以依電腦的要求計算控制器（M7a-10b，`test_firmware.py`），執行模型時可以由控制板以鎖步的方式計算（`apps/lockstep.py`，M7a-10c，`test_lockstep.py`），也可以配合實際時間執行並量測週期、抖動與逾時（M7a-10d）。圖形介面由選單「模擬」的「由控制板計算控制器…」使用（M7a-10e，`test_lockstep_gui.py`）。以上都尚未實機驗證。

實機測試由使用者依[程序](hw_tests/README.md)執行（R1 是 M7a-9，R2 是 M7a-10f，R3 是 R3-8，R4 是 M7-6d，R5 是 M7-7c 與 M7-7c-2，R6 是 M7-7e，R7 是 M7-8d，`test_hw_check*.py`），目前還沒有任何實機結果。

每個驅動都列出模擬裝置測試情形，並標示「尚未實機驗證」，或實機驗證的日期、設備型號與測試人員。
