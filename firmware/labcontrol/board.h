// 實際操作腳位的程式。Uno／Nano 與 ESP32 各一份，尚未實機驗證。
#pragma once

#include <Arduino.h>

#include "config.h"

#if defined(ARDUINO_ARCH_AVR)
#include <EEPROM.h>
#include <avr/wdt.h>
#elif defined(ARDUINO_ARCH_ESP32)
#if ESP_ARDUINO_VERSION_MAJOR < 3
#error "需要 esp32 函式庫 3.0 以上：在開發板管理員更新 esp32"
#endif
#include <driver/gpio.h>
#include <esp_random.h>
#include <esp_timer.h>
#endif

using labcontrol::Channel;

class ArduinoBoard : public labcontrol::Board {
 public:
  void send(const uint8_t *data, uint8_t size) override { Serial.write(data, size); }

  void prepareInput(const Channel &channel) override { pinMode(channel.pin, INPUT); }

#if defined(ARDUINO_ARCH_AVR)

  // micros() 約 71 分鐘繞回一次；主迴圈持續呼叫，因此不會漏算。
  uint64_t microseconds() override {
    const uint32_t now = micros();
    if (now < last_) high_++;
    last_ = now;
    return uint64_t(high_) << 32 | now;
  }

  void pinName(uint8_t pin, char *text) override {
    *text++ = pin >= A0 ? 'A' : 'D';
    itoa(pin >= A0 ? pin - A0 : pin, text, 10);
  }

  float read(const Channel &channel) override {
    if (channel.type == labcontrol::DIGITAL_IN) return digitalRead(channel.pin);
    return analogRead(channel.pin) * (LC_ANALOG_MAXIMUM / 1024);
  }

  void write(const Channel &channel, float value, bool first) override {
    if (channel.type == labcontrol::PWM_OUT) {
      analogWrite(channel.pin, int(value * 255 + 0.5f));  // 也會設定成輸出
      return;
    }
    // 先決定電位再設定成輸出，避免短暫輸出相反的值。
    digitalWrite(channel.pin, value != 0);
    if (first) pinMode(channel.pin, OUTPUT);
  }

  void release(const Channel &channel) override {
    digitalWrite(channel.pin, LOW);  // 同時停止 PWM
    pinMode(channel.pin, INPUT);
  }

 private:
  uint32_t last_ = 0;
  uint32_t high_ = 0;

#elif defined(ARDUINO_ARCH_ESP32)

  uint64_t microseconds() override { return esp_timer_get_time(); }

  void pinName(uint8_t pin, char *text) override { sprintf(text, "GPIO%u", unsigned(pin)); }

  float read(const Channel &channel) override {
    if (channel.type == labcontrol::DIGITAL_IN) return digitalRead(channel.pin);
    return analogReadMilliVolts(channel.pin) / 1000.0f;  // 使用晶片出廠的校正值
  }

  void write(const Channel &channel, float value, bool first) override {
    if (channel.type == labcontrol::ANALOG_OUT) {
      dacWrite(channel.pin, int(value / LC_ANALOG_MAXIMUM * 255 + 0.5f));
      return;
    }
    if (channel.type == labcontrol::PWM_OUT) {
      if (first) ledcAttach(channel.pin, LC_PWM_FREQUENCY, LC_PWM_BITS);
      // 占空比 1 是 2 的 LC_PWM_BITS 次方，少 1 就不是持續導通。
      ledcWrite(channel.pin, uint32_t(value * (1 << LC_PWM_BITS) + 0.5f));
      return;
    }
    if (first) {
      // digitalWrite 在設定成輸出之前沒有作用，因此直接決定電位，避免短暫輸出相反的值。
      gpio_set_level(gpio_num_t(channel.pin), value != 0);
      pinMode(channel.pin, OUTPUT);
    }
    digitalWrite(channel.pin, value != 0);
  }

  void release(const Channel &channel) override {
    // 函式庫把同一組 PWM 配給下一支腳位時，會先輸出上一次的占空比，因此先歸零。
    if (channel.type == labcontrol::PWM_OUT) ledcWrite(channel.pin, 0);
    pinMode(channel.pin, INPUT);  // 同時停止 PWM 或類比輸出
  }

#endif
};

#if defined(ARDUINO_ARCH_AVR)

class EepromStorage : public labcontrol::Storage {
 public:
  uint8_t load(uint8_t address) override { return EEPROM.read(address); }
  void store(uint8_t address, uint8_t value) override { EEPROM.update(address, value); }
};

// 沒有亂數產生器，以 EEPROM 的開機次數區分；每次開機可以配給 65536 個代碼。
inline uint32_t bootSalt() {
  EepromStorage storage;
  return labcontrol::countBoot(storage) << 16;
}

// 主迴圈停住時由晶片重新開機，腳位回到高阻抗。
inline void startHardwareWatchdog() {
  wdt_enable(WDTO_250MS);
}
inline void feedHardwareWatchdog() {
  wdt_reset();
}

#elif defined(ARDUINO_ARCH_ESP32)

inline uint32_t bootSalt() {
  return esp_random();
}

// 核心的程式在每次執行 loop() 時重新計時；期限由函式庫決定，通常是 5 秒。
inline void startHardwareWatchdog() {
  enableLoopWDT();
}
inline void feedHardwareWatchdog() {}

#endif
