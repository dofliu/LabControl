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

#include "config.h"
#include "lan_server.h"
#include "mqtt_link.h"

static_assert(sizeof LC_WIFI_NAME > 1, "在 wireless_secrets.h 填寫網路的名稱 LC_WIFI_NAME");
static_assert(
    labcontrol::keyLength(LC_KEY),
    "wireless_secrets.h 的 LC_KEY 須是 16 到 64 個半形字元，不可有空白；產生方式見該檔案");

#ifndef LC_PORT
#define LC_PORT 28500
#endif

// 0.6.0 以前的 wireless_secrets.h 沒有這些項目。
#ifndef LC_MQTT_BROKER
#define LC_MQTT_BROKER ""
#endif
#ifndef LC_MQTT_PORT
#define LC_MQTT_PORT 1883
#endif
#ifndef LC_MQTT_USER
#define LC_MQTT_USER ""
#endif
#ifndef LC_MQTT_PASSWORD
#define LC_MQTT_PASSWORD ""
#endif
#ifndef LC_MQTT_TOPIC
#define LC_MQTT_TOPIC ""
#endif
// 0.7.0 以前的 wireless_secrets.h 沒有這一項。
#ifndef LC_MQTT_SENSOR
#define LC_MQTT_SENSOR -1
#endif
static_assert(LC_MQTT_SENSOR < 0 || labcontrol::analogIndex(LC_CHANNELS, LC_CHANNEL_COUNT,
                                                            LC_MQTT_SENSOR) < LC_CHANNEL_COUNT,
              "wireless_secrets.h 的 LC_MQTT_SENSOR 須是 config.h 列出的類比輸入，例如 34");
static_assert(sizeof LC_MQTT_BROKER == 1 || labcontrol::topicLength(LC_MQTT_TOPIC),
              "wireless_secrets.h 的 LC_MQTT_TOPIC 不合規定；規則見範本");

class Wireless {
 public:
  Wireless(labcontrol::Firmware &firmware, labcontrol::Board &board)
      : firmware_(firmware), server_(firmware), mqtt_(firmware, board) {}

  void begin() {
    if (!firmware_.secure(LC_KEY)) return;
    if (sizeof LC_MQTT_BROKER > 1 &&
        !mqtt_.begin({LC_MQTT_BROKER, LC_MQTT_PORT, LC_MQTT_USER, LC_MQTT_PASSWORD, LC_MQTT_TOPIC}))
      Serial.print("\nLabControl：代理伺服器的設定不合規定，不使用 MQTT；位址須是 IPv4\n");
    if (LC_MQTT_SENSOR >= 0)
      mqtt_.report(labcontrol::analogIndex(LC_CHANNELS, LC_CHANNEL_COUNT, LC_MQTT_SENSOR),
                   SENSOR_PERIOD);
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
      pollBroker(now);
    } else if (now - tried_ >= RETRY) {
      Serial.printf("\nLabControl：還沒有加入無線網路（狀態 %d），再試一次\n", int(WiFi.status()));
      WiFi.disconnect();
      connect();
    }
  }

 private:
  static const uint32_t RETRY = 15000;  // 毫秒；函式庫自己也會重試，但不是每一種原因都會

  static const uint32_t SENSOR_PERIOD = 1000;  // 毫秒

  void pollBroker(uint32_t now) {
    mqtt_.poll(now);
    const bool ready = mqtt_.state() == labcontrol::MqttLink::READY;
    if (ready != ready_)
      Serial.print(ready ? "\nLabControl：已連上 MQTT 代理伺服器\n"
                         : "\nLabControl：MQTT 代理伺服器中斷，重新連線中\n");
    ready_ = ready;
    if (mqtt_.refused() != refused_ && mqtt_.refused())
      Serial.printf("\nLabControl：MQTT 代理伺服器拒絕（代碼 %u）\n", unsigned(mqtt_.refused()));
    refused_ = mqtt_.refused();
  }

  void connect() {
    tried_ = millis();
    WiFi.begin(LC_WIFI_NAME, sizeof LC_WIFI_PASSWORD > 1 ? LC_WIFI_PASSWORD : nullptr);
  }

  labcontrol::Firmware &firmware_;
  labcontrol::LanServer server_;
  labcontrol::MqttLink mqtt_;
  bool ready_ = false;
  uint8_t refused_ = 0;
  bool connected_ = false;
  uint32_t last_ = 0;
  uint32_t tried_ = 0;
};

#endif
