# LabControl

用於科學運算、模型建立、控制系統設計與計算模擬的 Python 桌面軟體。目標是用同一個模型走完：建模 → 模擬分析 → 控制設計 → 接硬體執行 → 實測比對。

> **目前版本 0.2.0，仍在開發初期。** 圖形介面可以開啟並執行模型檔、即時顯示波形與方塊圖，並用滑桿、儀表、2D 機構動畫等面板元件調整參數與顯示訊號，元件可由方塊圖的模組直接加入、自由擺放、修改與複製，並可存成面板檔；可以由空白的方塊圖開始，由模組面板加入模組，並移動、連接、修改參數、複製與刪除，並修改模擬設定，可以復原與重做，連線會自動避開模組，檢查出的問題可以點選後跳到該模組，執行或單步時可以用探針在連線旁顯示目前數值，也可以設定斷點，在條件成立時暫停，完成後存成模型檔。可以用 Python 建立並執行模型，內建 7 個訊號源、6 個數學、5 個邏輯與路由、3 個連續動態、3 個離散動態、3 個非線性、3 個輸出模組、PID 控制器與自訂 Python 函數，也可以在方塊圖把一組模組收成多層的子系統，存入自己的模組庫後在其他模型重複使用，並可存成模型檔，在命令列執行後輸出 CSV。沒有任何硬體功能。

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

不需要圖形介面時改用 `pip install -e .`。

## 使用

```bash
labcontrol          # 開啟圖形介面
labcontrol gui 模型檔      # 開啟圖形介面並載入模型檔
labcontrol info     # 顯示版本、套件安裝情形與外掛狀態
labcontrol check 模型檔    # 檢查模型檔
labcontrol run 模型檔      # 執行模型檔，輸出 CSV
labcontrol library  # 列出使用者模組庫（存成檔案、可重複使用的子系統）
```

四個可直接執行的範例（RC 與 RLC 電路、質量－彈簧－阻尼、直流馬達速度控制）中，後兩個附有操作面板，開啟後就能拖動滑桿並看到曲線改變。說明見 [examples/](examples/README.md)。

## 文件

| 文件 | 內容 |
|---|---|
| [docs/BLUEPRINT.md](docs/BLUEPRINT.md) | 功能範圍、優先級、里程碑與安全規則 |
| [ROADMAP.md](ROADMAP.md) | 工作清單與目前進度 |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | 使用說明 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架構、規格與套件選擇 |
| [docs/MODULES.md](docs/MODULES.md) | 模組目錄與驗證情形 |
| [訊號源](docs/blocks/sources.md)、[數學](docs/blocks/math.md)、[邏輯與路由](docs/blocks/logic.md)、[連續動態](docs/blocks/continuous.md)、[離散動態](docs/blocks/discrete.md)、[非線性](docs/blocks/nonlinear.md)、[輸出](docs/blocks/output.md)、[控制器](docs/blocks/control.md)、[自訂](docs/blocks/custom.md)、[子系統](docs/blocks/subsystem.md) | 各模組的公式、參數與例子 |
| [docs/TESTING.md](docs/TESTING.md) | 測試方法 |
| [docs/DEVLOG.md](docs/DEVLOG.md) | 開發紀錄 |

## 授權

尚未決定。第三方套件的授權列在 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 第 9 節。
