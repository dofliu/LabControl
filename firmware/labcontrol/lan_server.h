// 以 TCP 與 UDP 接受連線（docs/PROTOCOL.md 第 10 節），只有證明過身分的電腦能使用。
//
// 只使用 POSIX 的 socket，因此同一份程式可以在電腦上測試；無線網路的連線在 wireless.h。
// 所有動作都不等待：等待時不能檢查看門狗。
#pragma once

#include "firmware.h"

#if LC_IDENTITY

#if defined(ARDUINO_ARCH_ESP32)
#include <lwip/sockets.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#endif

namespace labcontrol {

class LanServer {
 public:
  // 韌體須先以 secure 設定金鑰。
  explicit LanServer(Firmware &firmware) : firmware_(firmware) {}

  // 處理已經收到的資料，須在主迴圈中持續呼叫。還沒有開啟連接埠時先開啟，失敗時傳回 false。
  bool poll(uint16_t port);

 private:
  static const uint8_t MAX_PEERS = 4;

  class Peer : public Link {  // 一個 TCP 連線
   public:
    Peer() : Link(true) {}
    void send(const uint8_t *data, uint8_t size) override;
    int socket = -1;
    bool broken = false;
    uint32_t order = 0;  // 第幾個接受的連線
  };

  class Mailbox : public Link {  // 一個 UDP 資料包的來源
   public:
    Mailbox() : Link(true) {}
    void send(const uint8_t *data, uint8_t size) override;
    int socket = -1;
    sockaddr_in from;
  };

  bool open(uint16_t port);
  void accept();
  void receive(Peer &peer);
  void receiveDatagram();
  static void close(Peer &peer);

  Firmware &firmware_;
  int listener_ = -1;
  uint32_t accepted_ = 0;
  Peer peers_[MAX_PEERS];
  Mailbox mailbox_;
  uint8_t buffer_[256];  // 比最長的封包長，因此放不下的資料包一定不正確
};

}  // namespace labcontrol

#endif
