// LabControl 控制板韌體的核心：通訊協定（docs/PROTOCOL.md 第 1 版）、輸出狀態與看門狗。
//
// 這裡不使用 Arduino 的函式，因此可以在電腦上編譯測試；和腳位有關的程式在 board.h。
// 行為以 src/labcontrol/io/simulated_firmware.py 為參考，修改時兩邊須一致。
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "controller.h"

namespace labcontrol {

const uint8_t PROTOCOL_VERSION = 1;
const uint8_t MAX_PAYLOAD = 128;
const uint8_t HEADER_SIZE = 10;
const uint8_t MAX_FRAME = HEADER_SIZE + MAX_PAYLOAD + 4;
const uint8_t MAX_READ = 30;      // 一次讀取的通道數，由回應的長度決定
const uint8_t MAX_CHANNELS = 48;  // 每個通道使用 10 個位元組的記憶體
const uint8_t NO_PIN = 255;
const uint8_t MAX_INPUTS = (MAX_PAYLOAD - 4) / 4;  // 控制器的輸入，另有步數
const uint8_t MAX_OUTPUTS = MAX_PAYLOAD / 4;

enum Type : uint8_t {
  ANALOG_IN,
  ANALOG_OUT,
  DIGITAL_IN,
  DIGITAL_OUT,
  PWM_OUT,
  SERVO_OUT,
  COUNTER_IN
};

// 伺服的值是每 20 ms 一個脈波的寬度（秒），或以 0 停止脈波。
constexpr float SERVO_MINIMUM = 0.0005f;
constexpr float SERVO_MAXIMUM = 0.0025f;

// 通道的名稱由種類與編號組成，例如 AI0、DO13、PWM3、SERVO9、CNT0。
// 計數通道使用兩支腳位，依序是編碼器的 A 相與 B 相；A 領先 B 時計數增加。
struct Channel {
  Type type;
  uint8_t number;
  uint8_t pin;
  uint8_t second;

  constexpr Channel(Type type, uint8_t number, uint8_t pin, uint8_t second = NO_PIN)
      : type(type), number(number), pin(pin), second(second) {}

  constexpr bool output() const {
    return type != ANALOG_IN && type != DIGITAL_IN && type != COUNTER_IN;
  }
  bool overlaps(const Channel &other) const {
    return pin == other.pin || pin == other.second ||
           (second != NO_PIN && (second == other.pin || second == other.second));
  }
};

// 正交解碼：每一相的每次變化計數一次（4 倍）。
// 把 A、B 的電位換成一個週期中的位置，A 領先 B 時依序是 0、1、2、3。
constexpr uint8_t quadraturePhase(bool a, bool b) {
  return uint8_t(b << 1 | (a != b));
}
// 兩個位置之間的計數。兩相同時改變時無法判斷方向，計為 0，因此來不及處理時會遺失計數。
constexpr int8_t quadratureStep(uint8_t from, uint8_t to) {
  return ((to - from) & 3) == 1 ? 1 : ((to - from) & 3) == 3 ? -1 : 0;
}

// 硬體計數器到達 +limit 或 -limit 時歸零；由前後兩次的讀值求出這段期間的變化。
// 兩次讀取之間的變化必須小於 limit 的一半。
constexpr int32_t counterChange(int32_t last, int32_t value, int32_t limit) {
  return value - last > limit / 2      ? value - last - limit
         : value - last < -(limit / 2) ? value - last + limit
                                       : value - last;
}

struct Info {
  const char *board;
  const char *firmware;
  const Channel *channels;
  uint8_t count;
  float analogMaximum;  // 類比通道的範圍是 0 到這個電壓
  uint8_t counterBits;  // 計數是這麼多位元的有正負號整數：16 或 32
  // 兩個不同腳位的通道是否共用硬體，因此不能同時使用；和順序無關。
  bool (*conflict)(const Channel &a, const Channel &b);
};

// 和實際的板子有關的動作。
class Board {
 public:
  virtual uint64_t microseconds() = 0;  // 開機後的時間，不可倒退
  virtual void send(const uint8_t *data, uint8_t size) = 0;
  virtual void pinName(uint8_t pin, char *text) = 0;  // 最多 7 個字元，另加結尾的 0
  // 對使用中的計數通道再次呼叫時，不可中斷計數或歸零。
  virtual void prepareInput(const Channel &channel) = 0;
  virtual float read(const Channel &channel) = 0;
  // 開機後累計的計數除以 2 的 32 次方的餘數；沒有選用的期間不計數，但不歸零。
  virtual uint32_t count(const Channel &channel) = 0;
  // first：這支腳位原本沒有驅動，須先設定成輸出。
  virtual void write(const Channel &channel, float value, bool first) = 0;
  virtual void release(const Channel &channel) = 0;  // 停止驅動或計數，回到高阻抗
};

class Firmware {
 public:
  Firmware(Board &board, const Info &info) : board_(board), info_(info) {}

  // salt 是連線代碼的起點，每次開機都必須不同。
  void begin(uint32_t salt) { token_ = salt; }
  void receive(uint8_t byte);
  void poll();  // 檢查看門狗，須在主迴圈中持續呼叫
  bool tripped() const { return tripped_; }

 private:
  enum Drive : uint8_t { IDLE, PARKED, DRIVEN };  // PARKED：先前的設定留下，停在安全值
  enum Phase : uint8_t { UNSET, READY, FAILED };  // 控制器：還沒重設、可以計算、輸出不正確

  void handle(uint8_t size);
  uint8_t execute(uint8_t type, const uint8_t *data, uint8_t size);
  uint8_t describe(const uint8_t *data, uint8_t size);
  uint8_t setup(const uint8_t *data, uint8_t size);
  uint8_t read(const uint8_t *data, uint8_t size);
  uint8_t write(const uint8_t *data, uint8_t size);
  uint8_t describeController(uint8_t size);
  uint8_t resetController(const uint8_t *data, uint8_t size);
  uint8_t step(const uint8_t *data, uint8_t size);
  uint32_t offer(uint32_t nonce);
  bool recognized(uint32_t session);
  bool usable(uint8_t index, bool output) const;
  bool valid(const Channel &channel, float value) const;
  void park();
  void reply(uint8_t type, uint32_t session, uint32_t sequence);

  void put(uint8_t byte) { out_[HEADER_SIZE + length_++] = byte; }
  void putFloat(float value);
  void putInteger(uint32_t value);
  void putText(const char *text);

  Board &board_;
  const Info &info_;

  uint8_t in_[MAX_FRAME + 1];
  uint8_t received_ = 0;
  bool overflow_ = false;
  uint8_t out_[MAX_FRAME];
  uint8_t length_ = 0;  // 回應的內容目前的長度

  uint32_t token_ = 0;
  bool offered_ = false;
  uint32_t offerNonce_ = 0;
  uint32_t offerSession_ = 0;
  uint32_t session_ = 0;
  uint32_t sequence_ = 0;

  bool selected_[MAX_CHANNELS] = {};
  Drive drive_[MAX_CHANNELS] = {};
  float safe_[MAX_CHANNELS] = {};
  float value_[MAX_CHANNELS] = {};
  uint32_t watchdog_ = 0;  // 微秒
  uint64_t written_ = 0;
  bool tripped_ = false;

  Phase phase_ = UNSET;
  uint32_t next_ = 0;                      // 下一個要計算的步數
  controller::Real results_[MAX_OUTPUTS];  // 上一步的輸出，重送時不重新計算
};

// 開機次數，用來讓沒有亂數產生器的板子每次開機使用不同的連線代碼。
// 輪流寫入 16 個位置以分散 EEPROM 的磨損；寫入中斷電的紀錄會因檢查碼不符而略過。
class Storage {
 public:
  virtual uint8_t load(uint8_t address) = 0;
  virtual void store(uint8_t address, uint8_t value) = 0;
};

const uint8_t BOOT_SLOTS = 16;
const uint8_t BOOT_BYTES = BOOT_SLOTS * 4;

uint32_t countBoot(Storage &storage);

}  // namespace labcontrol
