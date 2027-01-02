// LabControl 控制板韌體的核心：通訊協定（docs/PROTOCOL.md 第 1 版）、輸出狀態與看門狗。
//
// 這裡不使用 Arduino 的函式，因此可以在電腦上編譯測試；和腳位有關的程式在 board.h。
// 行為以 src/labcontrol/io/simulated_firmware.py 為參考，修改時兩邊須一致。
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "controller.h"

// 身分驗證用於無線連線。Uno 與 Nano 沒有網路，記憶體也不足，因此不包含。
#if defined(ARDUINO_ARCH_ESP32) || defined(CONFIG_IDF_TARGET_ESP32)
#define LC_IDENTITY 1
#else
#define LC_IDENTITY 0
#endif

namespace labcontrol {

const uint8_t PROTOCOL_VERSION = 1;
const uint8_t MAX_PAYLOAD = 128;
const uint8_t HEADER_SIZE = 10;
const uint8_t MAX_FRAME = HEADER_SIZE + MAX_PAYLOAD + 4;
const uint8_t TAG_SIZE = 8;     // 證明身分之後，每個封包的識別碼
const uint8_t NONCE_SIZE = 16;  // 證明身分使用的亂數
const uint8_t MIN_KEY = 16;
const uint8_t MAX_KEY = 64;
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

// 金鑰只能使用 ASCII 的 0x21 到 0x7E；傳回長度，不合規定時傳回 0。
constexpr uint8_t keyLength(const char *key, uint8_t size = 0) {
  return !key[size]                                              ? (size < MIN_KEY ? 0 : size)
         : size == MAX_KEY || key[size] < '!' || key[size] > '~' ? 0
                                                                 : keyLength(key, size + 1);
}

// 一個資料的來源，例如 USB 或一個網路連線。每個來源分開解碼，回應送回要求的來源。
class Link {
 public:
  // sealed：必須證明身分才能使用。USB 不使用，因為能接上它的人已經在控制板旁邊。
  explicit Link(bool sealed = false) : sealed_(sealed) {}
  virtual void send(const uint8_t *data, uint8_t size) = 0;  // 一個完整的封包
  // 改由另一個對象使用：忘記還沒有收完的資料。
  void clear() {
    received_ = 0;
    overflow_ = false;
    proven_ = 0;
  }
  // 第幾個證明身分的連線；最大的就是使用中的連線，0 是還沒有證明。
  uint32_t proven() const { return proven_; }

 private:
  friend class Firmware;
  const bool sealed_;
  bool overflow_ = false;
  uint8_t received_ = 0;
  uint8_t in_[MAX_FRAME + 1 + LC_IDENTITY * TAG_SIZE];
  uint32_t proven_ = 0;
};

// 和實際的板子有關的動作。
class Board {
 public:
  virtual uint64_t microseconds() = 0;  // 開機後的時間，不可倒退
#if LC_IDENTITY
  virtual void random(uint8_t *data, uint8_t size) = 0;  // 密碼等級的亂數
#endif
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
#if LC_IDENTITY
  // 設定金鑰，內容須持續存在。不合規定時傳回 false，此時不回應須證明身分的來源。
  bool secure(const char *key);
  // 讀取一個類比輸入，不需要連線，也不改變通道的設定。腳位正在作其他用途時傳回 false。
  bool sample(uint8_t index, float &value);
#endif
  void receive(Link &link, uint8_t byte);
  void poll();  // 檢查看門狗，須在主迴圈中持續呼叫
  bool tripped() const { return tripped_; }
  const Info &info() const { return info_; }

 private:
  enum Drive : uint8_t { IDLE, PARKED, DRIVEN };  // PARKED：先前的設定留下，停在安全值
  enum Phase : uint8_t { UNSET, READY, FAILED };  // 控制器：還沒重設、可以計算、輸出不正確

  // 配給、但還沒有使用的連線代碼。USB 與網路分開，因此網路上的 HELLO 不影響 USB 的連線。
  struct Offer {
    bool open;
    uint32_t nonce;
    uint32_t session;
  };

  void handle(Link &link, uint8_t size);
#if LC_IDENTITY
  void identify(Link &link, uint8_t type, uint32_t session, uint32_t sequence, const uint8_t *data,
                uint8_t size);
  void digest(const char *purpose, uint32_t session, const uint8_t *nonce, uint8_t *result) const;
  void tag(const uint8_t *data, uint8_t size, uint8_t *result) const;
#endif
  uint8_t execute(uint8_t type, const uint8_t *data, uint8_t size);
  uint8_t describe(const uint8_t *data, uint8_t size);
  uint8_t setup(const uint8_t *data, uint8_t size);
  uint8_t read(const uint8_t *data, uint8_t size);
  uint8_t write(const uint8_t *data, uint8_t size);
  uint8_t describeController(uint8_t size);
  uint8_t resetController(const uint8_t *data, uint8_t size);
  uint8_t step(const uint8_t *data, uint8_t size);
  uint32_t offer(bool sealed, uint32_t nonce);
  bool recognized(bool sealed, uint32_t session);
  bool usable(uint8_t index, bool output) const;
  bool valid(const Channel &channel, float value) const;
  float measure(const Channel &channel);
  void park();
  void reply(Link &link, uint8_t type, uint32_t session, uint32_t sequence, bool tagged = false);

  void put(uint8_t byte) { out_[FRONT + HEADER_SIZE + length_++] = byte; }
  void putFloat(float value);
  void putInteger(uint32_t value);
  void putText(const char *text);

  Board &board_;
  const Info &info_;

  static const uint8_t FRONT = 2;  // 分隔與 COBS 的第一個長度，因此可以就地編碼
  uint8_t out_[FRONT + MAX_FRAME + LC_IDENTITY * TAG_SIZE + 1];
  uint8_t length_ = 0;  // 回應的內容目前的長度

  uint32_t token_ = 0;
  Offer offers_[1 + LC_IDENTITY] = {};  // USB，以及須證明身分的來源
  uint32_t session_ = 0;
  uint32_t sequence_ = 0;
  bool sealed_ = false;  // 目前的連線是否證明過身分
#if LC_IDENTITY
  const char *key_ = nullptr;
  uint8_t keySize_ = 0;
  uint32_t offerSequence_ = 0;  // 以下用於還沒有證明身分的連線
  bool challenged_ = false;
  uint8_t challenge_[NONCE_SIZE];
  uint8_t sealKey_[32];  // 目前連線的識別碼的金鑰
  uint32_t proofs_ = 0;
#endif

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
