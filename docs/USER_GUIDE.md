# 使用說明

適用版本：0.0.1。本檔只說明已經可以使用的功能。

## 安裝

步驟見 [README](../README.md#安裝)。安裝後執行 `labcontrol info`，必要套件都應顯示版本編號。

## 開啟程式

執行 `labcontrol` 或 `python -m labcontrol`，會出現主視窗。目前視窗只有：

- **檔案 → 結束**（Ctrl+Q）：關閉程式。
- **說明 → 關於 LabControl**：顯示版本。

建立模型、模擬、操作面板與硬體連線都還沒有完成，進度見 [ROADMAP](../ROADMAP.md)。

## 常見問題

| 情形 | 處理方式 |
|---|---|
| 顯示「沒有安裝圖形介面套件」 | 在專案目錄執行 `pip install -e ".[gui]"` |
| Linux 顯示找不到 `libEGL.so.1` | Ubuntu 執行 `sudo apt install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfontconfig1` |

## 硬體安全

目前沒有任何硬體輸出功能。日後加入時，軟體的緊急停止按鈕**不能取代實體急停開關**；會動作或通電的設備都必須另外裝設可直接切斷動力的實體急停。
