// 無線連線的設定。複製成 wireless_secrets.h 再填寫；沒有那個檔案時，韌體不開啟無線網路。
//
// wireless_secrets.h 不納入版本管理，不可交給別人或公開。編譯好的韌體也含有這些內容。
// 只用於受信任的網路：傳送的內容沒有加密。
#pragma once

// 網路的名稱與密碼；ESP32 只能使用 2.4 GHz 的網路。沒有密碼的網路留白。
#define LC_WIFI_NAME ""
#define LC_WIFI_PASSWORD ""

// 金鑰，16 到 64 個半形字元，電腦須填入相同的內容。以下列指令產生：
//   python -c "from labcontrol.io.authentication import new_key; print(new_key())"
#define LC_KEY ""

// 選用：經由 MQTT 代理伺服器連接。位址留白時不使用；只能填 IPv4 位址，不能填主機名稱。
// 主題是 1 到 64 個英文字母、數字或 _ . - ，以 / 分開各層；每塊控制板須使用不同的主題。
// 帳號與密碼最多各 64 個位元組，代理伺服器不需要時留白；傳送時沒有加密。
#define LC_MQTT_BROKER ""
#define LC_MQTT_PORT 1883
#define LC_MQTT_USER ""
#define LC_MQTT_PASSWORD ""
#define LC_MQTT_TOPIC "lab/board1"

// 選用：每秒把一個類比輸入送到「主題/sensor」，用來測試電腦的「MQTT（只能讀取）」。
// 填入 GPIO 編號，例如 34；-1 是不送出。能讀取這個主題的人都看得到，沒有金鑰保護。
#define LC_MQTT_SENSOR -1
