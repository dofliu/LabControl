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
