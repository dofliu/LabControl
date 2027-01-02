// ESP32 的無線連線：加入網路、中斷後重新連線，並在序列埠顯示 IP 位址。
//
// 有 wireless_secrets.h 時才包含；做法見 docs/FIRMWARE.md。這個檔案只編譯過，沒有執行過。
#pragma once

#if defined(ARDUINO_ARCH_ESP32)
#if __has_include("wireless_secrets.h")
#include "wireless_secrets.h"
#define LC_WIRELESS 1
#endif
#endif

#if defined(LC_WIRELESS)

#include <Arduino.h>
#include <WiFi.h>

#include "lan_server.h"

static_assert(sizeof LC_WIFI_NAME > 1, "在 wireless_secrets.h 填寫網路的名稱 LC_WIFI_NAME");
static_assert(
    labcontrol::keyLength(LC_KEY),
    "wireless_secrets.h 的 LC_KEY 須是 16 到 64 個半形字元，不可有空白；產生方式見該檔案");

#ifndef LC_PORT
#define LC_PORT 28500
#endif

class Wireless {
 public:
  explicit Wireless(labcontrol::Firmware &firmware) : firmware_(firmware), server_(firmware) {}

  void begin() {
    if (!firmware_.secure(LC_KEY)) return;
    WiFi.persistent(false);  // 不另外存一份密碼
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);  // 省電模式會使每個回應多等待數十毫秒以上
    connect();
  }

  // 每毫秒最多處理一次，序列埠的資料才不會來不及讀取。
  void poll() {
    const uint32_t now = millis();
    if (now == last_) return;
    last_ = now;
    const bool connected = WiFi.status() == WL_CONNECTED;
    if (connected != connected_) {
      connected_ = connected;
      tried_ = now;
      // 電腦會略過不是封包的文字。
      if (connected)
        Serial.printf("\nLabControl：已加入無線網路，位址 %s，號碼 %u\n",
                      WiFi.localIP().toString().c_str(), unsigned(LC_PORT));
      else
        Serial.print("\nLabControl：無線網路中斷，重新連線中\n");
    }
    if (connected) {
      server_.poll(LC_PORT);
    } else if (now - tried_ >= RETRY) {
      Serial.printf("\nLabControl：還沒有加入無線網路（狀態 %d），再試一次\n", int(WiFi.status()));
      WiFi.disconnect();
      connect();
    }
  }

 private:
  static const uint32_t RETRY = 15000;  // 毫秒；函式庫自己也會重試，但不是每一種原因都會

  void connect() {
    tried_ = millis();
    WiFi.begin(LC_WIFI_NAME, sizeof LC_WIFI_PASSWORD > 1 ? LC_WIFI_PASSWORD : nullptr);
  }

  labcontrol::Firmware &firmware_;
  labcontrol::LanServer server_;
  bool connected_ = false;
  uint32_t last_ = 0;
  uint32_t tried_ = 0;
};

#endif
