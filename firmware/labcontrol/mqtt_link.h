// 經由 MQTT 代理伺服器接受要求（docs/PROTOCOL.md 第 12 節），只有證明過身分的電腦能使用。
//
// 只實作需要的部分：MQTT 3.1.1、QoS 0、沒有加密。和 lan_server.h 一樣只使用 POSIX 的 socket，
// 因此可以在電腦上測試；所有動作都不等待，因為等待時不能檢查看門狗。代理伺服器以 IPv4 位址指定，
// 查詢主機名稱會使主迴圈停住。
#pragma once

#include "firmware.h"

#if LC_IDENTITY

namespace labcontrol {

const uint8_t MAX_TOPIC = 64;
const uint8_t MAX_ACCOUNT = 64;  // 帳號與密碼各自的長度

constexpr bool topicCharacter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
         c == '.' || c == '-';
}
// 主題由 / 分開各層，每一層都不可空白；傳回長度，不合規定時傳回 0。
constexpr uint8_t topicLength(const char *text, uint8_t size = 0, bool empty = true) {
  return !text[size]                  ? (empty ? 0 : size)
         : size == MAX_TOPIC          ? 0
         : text[size] == '/'          ? (empty ? 0 : topicLength(text, size + 1, true))
         : topicCharacter(text[size]) ? topicLength(text, size + 1, false)
                                      : 0;
}

// 類比輸入的索引；沒有這個編號時傳回 count。
constexpr uint8_t analogIndex(const Channel *channels, uint8_t count, int number, uint8_t i = 0) {
  return i == count || (channels[i].type == ANALOG_IN && channels[i].number == number)
             ? i
             : analogIndex(channels, count, number, i + 1);
}

struct Broker {
  const char *host;  // IPv4 位址，例如 192.168.1.20
  uint16_t port;
  const char *user;  // 不需要帳號時是空的文字
  const char *password;
  const char *topic;
};

class MqttLink {
 public:
  enum State : uint8_t { IDLE, CONNECTING, GREETING, SUBSCRIBING, READY };

  // 韌體須先以 secure 設定金鑰。
  MqttLink(Firmware &firmware, Board &board) : firmware_(firmware), board_(board) {}

  // 內容須持續存在。位址、主題或帳號不合規定時傳回 false，之後 poll 不做任何事。
  bool begin(const Broker &broker);

  // 每隔 period 毫秒把一個類比輸入送到「主題/sensor」，不需要電腦要求。沒有呼叫時不送出。
  void report(uint8_t index, uint32_t period) {
    sensor_ = index;
    period_ = period;
  }

  // 處理已經收到的資料，並在中斷後重新連線；now 是毫秒，須在主迴圈中持續呼叫。
  void poll(uint32_t now);

  // 中斷連線，之後由 poll 重新連線。輸出由看門狗回到安全值，和拔除 USB 相同。
  void close();

  State state() const { return state_; }
  // 代理伺服器最近一次拒絕的代碼：1 到 5 是拒絕連線，128 是不允許訂閱；0 是沒有拒絕過。
  uint8_t refused() const { return refused_; }

 private:
  static const uint32_t RETRY = 5000;     // 中斷後隔多久再試
  static const uint32_t QUIET = 5000;     // 這麼久沒有往來時詢問代理伺服器
  static const uint32_t TIMEOUT = 10000;  // 這麼久沒有收到任何內容時視為中斷
  static const uint8_t KEEPALIVE = 15;  // 秒；代理伺服器超過它的 1.5 倍沒有收到內容時中斷
  static const uint8_t MAX_NAME = 32;  // 電腦這次連線的名稱

  enum Stage : uint8_t { HEADER, LENGTH, BODY };

  class Mailbox : public Link {  // 一個要求的來源
   public:
    explicit Mailbox(MqttLink &owner) : Link(true), owner_(owner) {}
    void send(const uint8_t *data, uint8_t size) override { owner_.publish(data, size); }

   private:
    MqttLink &owner_;
  };

  void connect();
  void connected();
  void receive();
  void parse(uint8_t byte);
  void packet();
  void request();
  void publish(const uint8_t *data, uint8_t size);
  void publishSensor();

  void start(uint8_t type) {
    type_ = type;
    size_ = 0;
  }
  void put(uint8_t byte) { out_[FRONT + size_++] = byte; }
  void put(const char *text);
  void putLength(uint16_t size);
  void finish();

  Firmware &firmware_;
  Board &board_;
  Broker broker_ = {};
  uint32_t host_ = 0;      // 網路的位元組順序
  uint8_t topicSize_ = 0;  // 0：沒有設定
  State state_ = IDLE;
  uint8_t refused_ = 0;
  int socket_ = -1;
  uint32_t now_ = 0;
  uint32_t tried_ = 0;
  uint32_t heard_ = 0;
  uint32_t sent_ = 0;
  uint32_t asked_ = 0;

  uint8_t sensor_ = 0;
  uint32_t period_ = 0;  // 0：不送出
  uint32_t reported_ = 0;
  uint32_t count_ = 0;    // 送出過幾個，也是訊息的編號
  bool waiting_ = false;  // 代理伺服器還沒有確認上一個

  Stage stage_ = HEADER;
  uint8_t header_ = 0;
  uint8_t shift_ = 0;
  uint32_t length_ = 0;
  uint32_t received_ = 0;
  uint8_t in_[MAX_TOPIC + MAX_NAME + 180];  // 比最長的要求長，因此放不下的一定不正確

  char name_[MAX_NAME];  // 目前的要求來自哪一個連線
  uint8_t nameSize_ = 0;
  Mailbox mailbox_{*this};

  static const uint8_t FRONT = 3;  // 種類與最多兩個位元組的長度
  uint8_t type_ = 0;
  uint16_t size_ = 0;
  uint8_t out_[FRONT + MAX_TOPIC + MAX_NAME + 2 * MAX_ACCOUNT + 180];
};

}  // namespace labcontrol

#endif
