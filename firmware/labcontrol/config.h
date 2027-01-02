// 腳位設定：這塊板子有哪些通道。可以刪除不使用的項目，或加入新的板子。
//
// 這裡列出的是「可以選用」的通道。同一支腳位可以有多個用途，連線時由電腦選擇其中一個；
// 沒有選用的腳位保持高阻抗。修改後須重新燒錄，並在電腦上重新讀取通道。
//
// 不可列出 USB 序列埠使用的腳位（Uno 是 0、1，ESP32 是 1、3）。
#pragma once

#include "firmware.h"

// 計數的位元數：16 或 32。模型的「計數輸入」與「編碼器換算」須填相同的數值。
#ifndef LC_COUNTER_BITS
#define LC_COUNTER_BITS 16
#endif
static_assert(LC_COUNTER_BITS == 16 || LC_COUNTER_BITS == 32, "計數的位元數只能是 16 或 32");

#if defined(ARDUINO_AVR_UNO) || defined(ARDUINO_AVR_NANO)

#if defined(ARDUINO_AVR_NANO)
#define LC_BOARD_NAME "Arduino Nano"
#else
#define LC_BOARD_NAME "Arduino Uno"
#endif

// 類比輸入的參考電壓就是板子的供電。以 USB 供電時常偏離 5 V，讀值會有相同比例的誤差；
// 以電表量測 5V 腳位後，可以把量到的值填在這裡。
const float LC_ANALOG_MAXIMUM = 5.0f;

// 沒有真正的類比輸出，analogWrite 是 PWM。D13 接板上的 LED，因此不作為輸入。
constexpr labcontrol::Channel LC_CHANNELS[] = {
    // A0 到 A5（腳位編號 14 到 19）
    {labcontrol::ANALOG_IN, 0, 14},
    {labcontrol::ANALOG_IN, 1, 15},
    {labcontrol::ANALOG_IN, 2, 16},
    {labcontrol::ANALOG_IN, 3, 17},
    {labcontrol::ANALOG_IN, 4, 18},
    {labcontrol::ANALOG_IN, 5, 19},
    {labcontrol::DIGITAL_IN, 2, 2},
    {labcontrol::DIGITAL_IN, 3, 3},
    {labcontrol::DIGITAL_IN, 4, 4},
    {labcontrol::DIGITAL_IN, 5, 5},
    {labcontrol::DIGITAL_IN, 6, 6},
    {labcontrol::DIGITAL_IN, 7, 7},
    {labcontrol::DIGITAL_IN, 8, 8},
    {labcontrol::DIGITAL_IN, 9, 9},
    {labcontrol::DIGITAL_IN, 10, 10},
    {labcontrol::DIGITAL_IN, 11, 11},
    {labcontrol::DIGITAL_IN, 12, 12},
    {labcontrol::DIGITAL_OUT, 2, 2},
    {labcontrol::DIGITAL_OUT, 3, 3},
    {labcontrol::DIGITAL_OUT, 4, 4},
    {labcontrol::DIGITAL_OUT, 5, 5},
    {labcontrol::DIGITAL_OUT, 6, 6},
    {labcontrol::DIGITAL_OUT, 7, 7},
    {labcontrol::DIGITAL_OUT, 8, 8},
    {labcontrol::DIGITAL_OUT, 9, 9},
    {labcontrol::DIGITAL_OUT, 10, 10},
    {labcontrol::DIGITAL_OUT, 11, 11},
    {labcontrol::DIGITAL_OUT, 12, 12},
    {labcontrol::DIGITAL_OUT, 13, 13},
    // 只有這六支腳位有硬體 PWM；頻率約 490 Hz，5 與 6 約 980 Hz
    {labcontrol::PWM_OUT, 3, 3},
    {labcontrol::PWM_OUT, 5, 5},
    {labcontrol::PWM_OUT, 6, 6},
    {labcontrol::PWM_OUT, 9, 9},
    {labcontrol::PWM_OUT, 10, 10},
    {labcontrol::PWM_OUT, 11, 11},
    // 伺服只能使用計時器 1 的兩支腳位
    {labcontrol::SERVO_OUT, 9, 9},
    {labcontrol::SERVO_OUT, 10, 10},
    // 編碼器的 A 相與 B 相。只有 2 與 3 有外部中斷，因此只能有這一個計數通道；
    // 方向相反時在模型的「編碼器換算」選反向，或對調兩相的接線。
    {labcontrol::COUNTER_IN, 0, 2, 3},
};

// 9 與 10 共用計時器 1，不能一個輸出 PWM、另一個控制伺服。
inline bool LC_CONFLICT(const labcontrol::Channel &a, const labcontrol::Channel &b) {
  const bool shared = (a.pin == 9 || a.pin == 10) && (b.pin == 9 || b.pin == 10);
  return shared && ((a.type == labcontrol::SERVO_OUT && b.type == labcontrol::PWM_OUT) ||
                    (a.type == labcontrol::PWM_OUT && b.type == labcontrol::SERVO_OUT));
}

#elif defined(CONFIG_IDF_TARGET_ESP32)

// 只適用原始的 ESP32（例如 ESP32-WROOM-32 開發板），不適用 S2、S3、C3 等型號。
#define LC_BOARD_NAME "ESP32"

const float LC_ANALOG_MAXIMUM = 3.3f;
const uint32_t LC_PWM_FREQUENCY = 1000;  // Hz
const uint8_t LC_PWM_BITS = 12;

// 沒有列出：6 到 11（快閃記憶體）、1 與 3（USB 序列埠）、0、5、12、15（決定開機方式）、
// 14（開機時會有訊號）、16 與 17（有些模組用於 PSRAM）。類比輸入只用 ADC1。
constexpr labcontrol::Channel LC_CHANNELS[] = {
    // 34、35、36、39 只能作為輸入
    {labcontrol::ANALOG_IN, 32, 32},
    {labcontrol::ANALOG_IN, 33, 33},
    {labcontrol::ANALOG_IN, 34, 34},
    {labcontrol::ANALOG_IN, 35, 35},
    {labcontrol::ANALOG_IN, 36, 36},
    {labcontrol::ANALOG_IN, 39, 39},
    // 8 位元的類比輸出（DAC）
    {labcontrol::ANALOG_OUT, 25, 25},
    {labcontrol::ANALOG_OUT, 26, 26},
    {labcontrol::DIGITAL_IN, 4, 4},
    {labcontrol::DIGITAL_IN, 13, 13},
    {labcontrol::DIGITAL_IN, 18, 18},
    {labcontrol::DIGITAL_IN, 19, 19},
    {labcontrol::DIGITAL_IN, 21, 21},
    {labcontrol::DIGITAL_IN, 22, 22},
    {labcontrol::DIGITAL_IN, 23, 23},
    {labcontrol::DIGITAL_IN, 27, 27},
    {labcontrol::DIGITAL_IN, 34, 34},
    {labcontrol::DIGITAL_IN, 35, 35},
    // 許多開發板的 LED 接在 2；它也影響燒錄，外接電路不可把它拉到高電位
    {labcontrol::DIGITAL_OUT, 2, 2},
    {labcontrol::DIGITAL_OUT, 4, 4},
    {labcontrol::DIGITAL_OUT, 13, 13},
    {labcontrol::DIGITAL_OUT, 18, 18},
    {labcontrol::DIGITAL_OUT, 19, 19},
    {labcontrol::DIGITAL_OUT, 21, 21},
    {labcontrol::DIGITAL_OUT, 22, 22},
    {labcontrol::DIGITAL_OUT, 23, 23},
    {labcontrol::DIGITAL_OUT, 25, 25},
    {labcontrol::DIGITAL_OUT, 26, 26},
    {labcontrol::DIGITAL_OUT, 27, 27},
    {labcontrol::PWM_OUT, 4, 4},
    {labcontrol::PWM_OUT, 13, 13},
    {labcontrol::PWM_OUT, 18, 18},
    {labcontrol::PWM_OUT, 19, 19},
    {labcontrol::PWM_OUT, 21, 21},
    {labcontrol::PWM_OUT, 22, 22},
    {labcontrol::PWM_OUT, 23, 23},
    {labcontrol::PWM_OUT, 25, 25},
    {labcontrol::PWM_OUT, 26, 26},
    {labcontrol::PWM_OUT, 27, 27},
    // 編號最大的 LEDC 通道留給伺服，見 board.h；最多 6 個
    {labcontrol::SERVO_OUT, 18, 18},
    {labcontrol::SERVO_OUT, 19, 19},
    {labcontrol::SERVO_OUT, 21, 21},
    {labcontrol::SERVO_OUT, 22, 22},
    // 編碼器的 A 相與 B 相，最多 8 個。34 與 35 沒有內部的上拉電阻
    {labcontrol::COUNTER_IN, 0, 18, 19},
    {labcontrol::COUNTER_IN, 1, 22, 23},
    {labcontrol::COUNTER_IN, 2, 34, 35},
};

// PWM 與伺服使用不同的計時器，沒有衝突。
inline bool LC_CONFLICT(const labcontrol::Channel &, const labcontrol::Channel &) {
  return false;
}

#else
#error "還沒有這塊板子的腳位設定：請在 config.h 加入通道的清單"
#endif

const uint8_t LC_CHANNEL_COUNT = sizeof LC_CHANNELS / sizeof LC_CHANNELS[0];
static_assert(sizeof LC_CHANNELS / sizeof LC_CHANNELS[0] <= labcontrol::MAX_CHANNELS,
              "通道太多：減少通道，或提高 MAX_CHANNELS 並確認記憶體足夠");

const labcontrol::Info LC_INFO = {LC_BOARD_NAME,     "0.5.0",         LC_CHANNELS, LC_CHANNEL_COUNT,
                                  LC_ANALOG_MAXIMUM, LC_COUNTER_BITS, LC_CONFLICT};
