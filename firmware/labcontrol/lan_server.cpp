#include "lan_server.h"

#if LC_IDENTITY

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>
#if !defined(ARDUINO_ARCH_ESP32)
#include <netinet/tcp.h>
#endif

namespace labcontrol {

namespace {

bool stopWaiting(int socket) {
  const int flags = fcntl(socket, F_GETFL, 0);
  return flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0;
}

// 開啟並使用這個號碼；失敗時傳回 -1。
int bound(int type, uint16_t port) {
  const int found = ::socket(AF_INET, type, 0);
  if (found < 0) return -1;
  const int on = 1;
  if (type == SOCK_STREAM) setsockopt(found, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
  sockaddr_in address;
  memset(&address, 0, sizeof address);
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_ANY);
  address.sin_port = htons(port);
  if (stopWaiting(found) &&
      bind(found, reinterpret_cast<sockaddr *>(&address), sizeof address) == 0)
    return found;
  ::close(found);
  return -1;
}

}  // namespace

bool LanServer::poll(uint16_t port) {
  if (listener_ < 0 && !open(port)) return false;
  accept();
  for (Peer &peer : peers_)
    if (peer.socket >= 0) receive(peer);
  receiveDatagram();
  return true;
}

bool LanServer::open(uint16_t port) {
  const int stream = bound(SOCK_STREAM, port);
  if (stream < 0) return false;
  const int datagram = bound(SOCK_DGRAM, port);
  if (datagram < 0 || listen(stream, MAX_PEERS) != 0) {
    ::close(stream);
    if (datagram >= 0) ::close(datagram);
    return false;
  }
  listener_ = stream;
  mailbox_.socket = datagram;
  return true;
}

// 全部使用中時，關閉最早證明身分的連線，還沒有證明的優先：網路中斷後留下的連線無法得知已經失效，
// 不可占滿位置而使電腦無法重新連線；沒有金鑰的人也不能擠掉使用中的連線。
void LanServer::accept() {
  const int found = ::accept(listener_, nullptr, nullptr);
  if (found < 0) return;
  Peer *chosen = &peers_[0];
  for (Peer &peer : peers_) {
    if (chosen->socket < 0) break;
    if (peer.socket < 0 || peer.proven() < chosen->proven() ||
        (peer.proven() == chosen->proven() && peer.order < chosen->order))
      chosen = &peer;
  }
  close(*chosen);
  const int on = 1;
  // 否則很短的回應會等待前一個的確認。
  if (!stopWaiting(found) || setsockopt(found, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on) != 0) {
    ::close(found);
    return;
  }
  chosen->socket = found;
  chosen->order = ++accepted_;
}

void LanServer::receive(Peer &peer) {
  const int size = recv(peer.socket, buffer_, sizeof buffer_, 0);
  if (size < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return;
  for (int i = 0; i < size && !peer.broken; i++) firmware_.receive(peer, buffer_[i]);
  if (size <= 0 || peer.broken) close(peer);  // 輸出由看門狗回到安全值，和拔除 USB 相同
}

void LanServer::close(Peer &peer) {
  if (peer.socket >= 0) ::close(peer.socket);
  peer.socket = -1;
  peer.broken = false;
  peer.clear();
}

// 每個資料包是完整的封包，不可和其他資料包的片段接在一起。
void LanServer::receiveDatagram() {
  socklen_t length = sizeof mailbox_.from;
  const int size = recvfrom(mailbox_.socket, buffer_, sizeof buffer_, 0,
                            reinterpret_cast<sockaddr *>(&mailbox_.from), &length);
  if (size <= 0 || size == int(sizeof buffer_)) return;
  mailbox_.clear();
  for (int i = 0; i < size; i++) firmware_.receive(mailbox_, buffer_[i]);
}

// 對方不讀取而放不下時關閉連線，不可等待，也不可只送出一部分。
void LanServer::Peer::send(const uint8_t *data, uint8_t size) {
  if (!broken && ::send(socket, data, size, MSG_NOSIGNAL) != int(size)) broken = true;
}

void LanServer::Mailbox::send(const uint8_t *data, uint8_t size) {
  sendto(socket, data, size, 0, reinterpret_cast<sockaddr *>(&from), sizeof from);
}

}  // namespace labcontrol

#endif
