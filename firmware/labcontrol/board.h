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
#include <driver/pulse_cnt.h>
#include <esp_random.h>
#include <esp_timer.h>
#endif

using labcontrol::Channel;

#if defined(ARDUINO_ARCH_AVR)

// 正交解碼由 INT0 與 INT1 的中斷處理，兩相的每次變化都計數。中斷直接讀取腳位，
// 不經過 attachInterrupt，因為它的額外時間會降低可用的最高頻率。
constexpr bool usesInterrupts(const Channel *channel, const Channel *end) {
  return channel == end || ((channel->type != labcontrol::COUNTER_IN ||
                             (channel->pin == 2 && channel->second == 3)) &&
                            usesInterrupts(channel + 1, end));
}
static_assert(usesInterrupts(LC_CHANNELS, LC_CHANNELS + LC_CHANNEL_COUNT),
              "Uno 與 Nano 的計數通道只能使用 2（A 相）與 3（B 相），因為只有它們有外部中斷");

static volatile uint32_t quadratureCount = 0;
static volatile uint8_t quadratureLast;

static inline uint8_t quadratureNow() {
  const uint8_t pins = PIND;
  return labcontrol::quadraturePhase(pins & _BV(PD2), pins & _BV(PD3));
}

ISR(INT0_vect) {
  const uint8_t now = quadratureNow();
  quadratureCount += labcontrol::quadratureStep(quadratureLast, now);
  quadratureLast = now;
}
ISR(INT1_vect, ISR_ALIASOF(INT0_vect));

#endif

class UsbLink : public labcontrol::Link {
 public:
  void send(const uint8_t *data, uint8_t size) override { Serial.write(data, size); }
};

class ArduinoBoard : public labcontrol::Board {
 public:
  void prepareInput(const Channel &channel) override {
    if (channel.type == labcontrol::COUNTER_IN) return startCounting(channel);
    pinMode(channel.pin, INPUT);
  }

#if defined(ARDUINO_ARCH_AVR)

  void poll() {}  // 計數由中斷處理

  uint32_t count(const Channel &) override {
    noInterrupts();
    const uint32_t count = quadratureCount;
    interrupts();
    return count;
  }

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
    if (channel.type == labcontrol::SERVO_OUT) return writeServo(channel.pin, value, first);
    if (channel.type == labcontrol::PWM_OUT) {
      if (first && onTimer1(channel.pin)) setTimer1(false);
      analogWrite(channel.pin, int(value * 255 + 0.5f));  // 也會設定成輸出
      return;
    }
    // 先決定電位再設定成輸出，避免短暫輸出相反的值。
    digitalWrite(channel.pin, value != 0);
    if (first) pinMode(channel.pin, OUTPUT);
  }

  void release(const Channel &channel) override {
    if (channel.type == labcontrol::COUNTER_IN) {
      EIMSK &= ~(_BV(INT0) | _BV(INT1));
      pinMode(channel.pin, INPUT);
      pinMode(channel.second, INPUT);
      return;
    }
    if (channel.type == labcontrol::SERVO_OUT) stopPulses(channel.pin);
    digitalWrite(channel.pin, LOW);  // 同時停止 PWM
    pinMode(channel.pin, INPUT);
    if (channel.type == labcontrol::PWM_OUT && onTimer1(channel.pin))
      clearCompareOutput(channel.pin);
  }

 private:
  void startCounting(const Channel &channel) {
    if (EIMSK & _BV(INT0)) return;  // 已經在計數
    // 許多編碼器的輸出只能拉低，因此使用內部的上拉電阻，並等電位穩定。
    pinMode(channel.pin, INPUT_PULLUP);
    pinMode(channel.second, INPUT_PULLUP);
    delayMicroseconds(100);
    noInterrupts();
    EICRA = _BV(ISC00) | _BV(ISC10);  // 每次變化
    quadratureLast = quadratureNow();
    EIMSK |= _BV(INT0) | _BV(INT1);
    interrupts();
  }

  // 伺服的脈波由計時器 1 的硬體產生，不使用中斷，因此通訊不會使脈寬抖動。
  // 每 0.5 微秒計數一次，40000 次是 20 毫秒；脈波由計數 0 開始。
  static constexpr uint16_t SERVO_TOP = 39999;
  static constexpr uint16_t SERVO_LONGEST = uint16_t(labcontrol::SERVO_MAXIMUM * 2e6f + 0.5f);

  static bool onTimer1(uint8_t pin) { return pin == 9 || pin == 10; }
  static uint8_t compareOutput(uint8_t pin) { return pin == 9 ? _BV(COM1A1) : _BV(COM1B1); }

  // 只在兩支腳位都沒有使用計時器 1 時切換，由 LC_CONFLICT 保證。
  void setTimer1(bool servo) {
    if (servo_ == servo) return;
    servo_ = servo;
    TCCR1B = 0;  // 停止計數
    if (servo) {
      TCCR1A = _BV(WGM11);
      TCCR1B = _BV(WGM13) | _BV(WGM12);  // 先選擇模式，才能寫入 ICR1
      ICR1 = SERVO_TOP;
      TCNT1 = SERVO_LONGEST + 1;  // 由兩個脈波之間開始
      TCCR1B |= _BV(CS11);
    } else {  // Arduino 的初始設定
      TCCR1A = _BV(WGM10);
      TCNT1 = 0;
      TCCR1B = _BV(CS11) | _BV(CS10);
    }
  }

  void writeServo(uint8_t pin, float value, bool first) {
    if (first) {
      setTimer1(true);
      digitalWrite(pin, LOW);
      pinMode(pin, OUTPUT);
    }
    if (value == 0) return stopPulses(pin);
    // 新的寬度由下一個脈波開始使用，不會改變進行中的脈波。
    const uint16_t compare = uint16_t(value * 2e6f + 0.5f) - 1;
    if (pin == 9)
      OCR1A = compare;
    else
      OCR1B = compare;
    TCCR1A |= compareOutput(pin);
  }

  // 等進行中的脈波結束才停止，最多約 3 毫秒；截斷的脈波會被當成另一個角度。
  void stopPulses(uint8_t pin) {
    const uint8_t mask = compareOutput(pin);
    while (TCCR1A & mask) {
      noInterrupts();
      const uint16_t count = TCNT1;
      if (count > SERVO_LONGEST && count < SERVO_TOP - 100) TCCR1A &= ~mask;
      interrupts();
    }
  }

  // PWM 停止時，計時器可能記住高電位，之後改為伺服會先輸出一段過長的脈波。
  // 強制比對只能在非 PWM 的模式使用，因此短暫切換。
  static void clearCompareOutput(uint8_t pin) {
    noInterrupts();
    const uint8_t a = TCCR1A, b = TCCR1B;
    TCCR1B = b & ~(_BV(WGM13) | _BV(WGM12));
    TCCR1A = (a & ~(_BV(WGM11) | _BV(WGM10))) | compareOutput(pin);
    TCCR1C = pin == 9 ? _BV(FOC1A) : _BV(FOC1B);
    TCCR1A = a;
    TCCR1B = b;
    interrupts();
  }

  bool servo_ = false;
  uint32_t last_ = 0;
  uint32_t high_ = 0;

#elif defined(ARDUINO_ARCH_ESP32)

  uint64_t microseconds() override { return esp_timer_get_time(); }

  // 無線電開啟時才是真正的亂數；這裡只在收到無線連線的要求時使用。
  void random(uint8_t *data, uint8_t size) override { esp_fill_random(data, size); }

  // 計數器到達上下限時歸零，因此在主迴圈持續累計；兩次之間不可超過約 16,000 個計數。
  void poll() {
    for (Counter &counter : counters_) {
      if (!counter.unit) continue;
      int value = 0;
      ESP_ERROR_CHECK(pcnt_unit_get_count(counter.unit, &value));
      counter.total += labcontrol::counterChange(counter.last, value, COUNTER_LIMIT);
      counter.last = value;
    }
  }

  uint32_t count(const Channel &channel) override {
    poll();
    return counters_[order(channel)].total;
  }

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
    if (channel.type == labcontrol::SERVO_OUT) {
      if (first) ledcAttachChannel(channel.pin, 50, SERVO_BITS, servoChannel(channel));
      // 由下一個週期開始使用，不會截斷進行中的脈波；0 是持續低電位。
      ledcWrite(channel.pin, uint32_t(value * 50 * (1UL << SERVO_BITS) + 0.5f));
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
    if (channel.type == labcontrol::COUNTER_IN) return stopCounting(channel);
    // 函式庫把同一組 PWM 配給下一支腳位時，會先輸出上一次的占空比，因此先歸零。
    const bool servo = channel.type == labcontrol::SERVO_OUT;
    if (servo || channel.type == labcontrol::PWM_OUT) ledcWrite(channel.pin, 0);
    if (servo) delay(21);         // 等這個週期結束，不可截斷脈波
    pinMode(channel.pin, INPUT);  // 同時停止 PWM 或類比輸出
  }

 private:
  static constexpr uint8_t SERVO_BITS = 16;  // 解析度約 0.3 微秒

  static constexpr int COUNTER_LIMIT = 32767;

  struct Counter {
    pcnt_unit_handle_t unit;
    pcnt_channel_handle_t a, b;
    int last;
    uint32_t total;
  };
  Counter counters_[8] = {};  // ESP32 的 PCNT 有 8 個單元

  // 硬體計數的錯誤（例如單元不足）會使晶片重新開機，不會傳回錯誤的計數。
  void startCounting(const Channel &channel) {
    Counter &counter = counters_[order(channel)];
    if (counter.unit) return;  // 已經在計數
    pinMode(channel.pin, INPUT_PULLUP);
    pinMode(channel.second, INPUT_PULLUP);
    pcnt_unit_config_t unit = {};
    unit.low_limit = -COUNTER_LIMIT;
    unit.high_limit = COUNTER_LIMIT;
    ESP_ERROR_CHECK(pcnt_new_unit(&unit, &counter.unit));
    pcnt_glitch_filter_config_t filter = {};
    filter.max_glitch_ns = 1000;  // 略過短於 1 微秒的雜訊
    ESP_ERROR_CHECK(pcnt_unit_set_glitch_filter(counter.unit, &filter));
    // A 上升而 B 是低電位時增加；B 是高電位時方向相反。B 相的規則相反，因此每個週期共 4 次。
    addEdges(counter.unit, channel.pin, channel.second, false, &counter.a);
    addEdges(counter.unit, channel.second, channel.pin, true, &counter.b);
    delayMicroseconds(100);  // 等電位穩定
    ESP_ERROR_CHECK(pcnt_unit_enable(counter.unit));
    ESP_ERROR_CHECK(pcnt_unit_clear_count(counter.unit));
    counter.last = 0;
    ESP_ERROR_CHECK(pcnt_unit_start(counter.unit));
  }

  static void addEdges(pcnt_unit_handle_t unit, uint8_t edge, uint8_t level, bool up,
                       pcnt_channel_handle_t *channel) {
    pcnt_chan_config_t pins = {};
    pins.edge_gpio_num = edge;
    pins.level_gpio_num = level;
    ESP_ERROR_CHECK(pcnt_new_channel(unit, &pins, channel));
    const auto more = PCNT_CHANNEL_EDGE_ACTION_INCREASE, less = PCNT_CHANNEL_EDGE_ACTION_DECREASE;
    // 依序是 edge 上升與下降、level 是高與低電位時的動作。
    ESP_ERROR_CHECK(pcnt_channel_set_edge_action(*channel, up ? more : less, up ? less : more));
    ESP_ERROR_CHECK(pcnt_channel_set_level_action(*channel, PCNT_CHANNEL_LEVEL_ACTION_KEEP,
                                                  PCNT_CHANNEL_LEVEL_ACTION_INVERSE));
  }

  void stopCounting(const Channel &channel) {
    Counter &counter = counters_[order(channel)];
    poll();  // 保留到目前為止的計數
    ESP_ERROR_CHECK(pcnt_unit_stop(counter.unit));
    ESP_ERROR_CHECK(pcnt_unit_disable(counter.unit));
    ESP_ERROR_CHECK(pcnt_del_channel(counter.a));
    ESP_ERROR_CHECK(pcnt_del_channel(counter.b));
    ESP_ERROR_CHECK(pcnt_del_unit(counter.unit));
    counter.unit = nullptr;
    pinMode(channel.pin, INPUT);
    pinMode(channel.second, INPUT);
  }

  // 同一種通道中的第幾個。
  static uint8_t order(const Channel &channel) {
    uint8_t before = 0;
    for (const Channel *c = LC_CHANNELS; c != &channel; c++) before += c->type == channel.type;
    return before;
  }

  // 由 LEDC 的最後一個通道往前使用；PWM 由函式庫從 0 開始配給，因此不會共用計時器。
  static uint8_t servoChannel(const Channel &channel) { return 15 - order(channel); }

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
