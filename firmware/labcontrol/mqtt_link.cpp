#include "mqtt_link.h"

#if LC_IDENTITY

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#if defined(ARDUINO_ARCH_ESP32)
#include <lwip/sockets.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#endif

namespace labcontrol {

namespace {

enum Packet : uint8_t {
  CONNECT = 0x10,
  CONNACK = 0x20,
  PUBLISH = 0x30,
  PUBACK = 0x40,
  SUBSCRIBE = 0x82,
  SUBACK = 0x90,
  PINGREQ = 0xC0,
};
const uint8_t RETAINED = 0x01;
const uint8_t QOS = 0x06;
const uint8_t CONFIRMED = 0x02;  // QoS 1
const uint8_t FAILURE = 0x80;

const char REQUEST[] = "/request/";
const char REPLY[] = "/reply/";
const char SENSOR[] = "/sensor";

bool alphanumeric(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

}  // namespace

bool MqttLink::begin(const Broker &broker) {
  in_addr address;
  const size_t user = strlen(broker.user), password = strlen(broker.password);
  topicSize_ = 0;
  if (inet_pton(AF_INET, broker.host, &address) != 1 || !broker.port || user > MAX_ACCOUNT ||
      password > MAX_ACCOUNT || (password && !user))
    return false;
  broker_ = broker;
  host_ = address.s_addr;
  topicSize_ = topicLength(broker.topic);
  return topicSize_;
}

void MqttLink::poll(uint32_t now) {
  now_ = now;
  if (!topicSize_) return;
  if (state_ == IDLE) {
    if (!tried_ || now - tried_ >= RETRY) connect();
    return;
  }
  if (state_ == CONNECTING)
    connected();
  else
    receive();
  if (state_ == IDLE) return;
  if (now - heard_ >= TIMEOUT) return close();
  if (state_ == READY && (now - heard_ >= QUIET || now - sent_ >= QUIET) && now - asked_ >= QUIET) {
    asked_ = now;
    start(PINGREQ);
    finish();
  }
  if (state_ == READY && period_ && now - reported_ >= period_) {
    reported_ = now;
    publishSensor();
  }
}

void MqttLink::connect() {
  tried_ = now_ ? now_ : 1;  // 0 是還沒有試過
  socket_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (socket_ < 0) return;
  const int flags = fcntl(socket_, F_GETFL, 0), on = 1;
  sockaddr_in address;
  memset(&address, 0, sizeof address);
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = host_;
  address.sin_port = htons(broker_.port);
  if (flags < 0 || fcntl(socket_, F_SETFL, flags | O_NONBLOCK) != 0 ||
      setsockopt(socket_, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on) != 0 ||
      (::connect(socket_, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0 &&
       errno != EINPROGRESS))
    return close();
  state_ = CONNECTING;
  waiting_ = false;
  stage_ = HEADER;
  heard_ = sent_ = asked_ = now_;
}

// 連線完成時送出 CONNECT。
void MqttLink::connected() {
  fd_set ready;
  FD_ZERO(&ready);
  FD_SET(socket_, &ready);
  timeval none = {0, 0};
  const int found = select(socket_ + 1, nullptr, &ready, nullptr, &none);
  if (found == 0) return;
  int problem = 0;
  socklen_t size = sizeof problem;
  if (found < 0 || getsockopt(socket_, SOL_SOCKET, SO_ERROR, &problem, &size) != 0 || problem)
    return close();

  const bool user = *broker_.user, password = *broker_.password;
  // 相同的代號會使先前的連線中斷，因此每次使用不同的。
  char id[] = "labcontrol-............";
  uint8_t random[6];
  board_.random(random, sizeof random);
  for (uint8_t i = 0; i < 12; i++)
    id[11 + i] = "0123456789abcdef"[random[i / 2] >> (i % 2 * 4) & 15];
  start(CONNECT);
  put("MQTT");
  put(4);                                                 // 3.1.1 版
  put(0x02 | (user ? 0x80 : 0) | (password ? 0x40 : 0));  // 不保留離線期間的訊息
  putLength(KEEPALIVE);
  put(id);
  if (user) put(broker_.user);
  if (password) put(broker_.password);
  state_ = GREETING;
  finish();
}

void MqttLink::receive() {
  uint8_t data[256];
  const int size = recv(socket_, data, sizeof data, 0);
  if (size < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return;
  if (size <= 0) return close();
  heard_ = now_;
  for (int i = 0; i < size && state_ != IDLE; i++) parse(data[i]);
}

void MqttLink::parse(uint8_t byte) {
  switch (stage_) {
    case HEADER:
      header_ = byte;
      length_ = received_ = shift_ = 0;
      stage_ = LENGTH;
      return;
    case LENGTH:
      length_ |= uint32_t(byte & 0x7F) << shift_;
      shift_ += 7;
      if (byte & 0x80) {
        if (shift_ == 28) close();  // 長度最多 4 個位元組，這不是 MQTT
        return;
      }
      stage_ = BODY;
      break;
    case BODY:
      if (received_ < sizeof in_) in_[received_] = byte;
      received_++;
  }
  if (received_ < length_) return;
  stage_ = HEADER;
  if (length_ <= sizeof in_) packet();  // 放不下的不是要求，略過
}

void MqttLink::packet() {
  const uint8_t type = header_ & 0xF0;
  if (type == PUBLISH) {
    // 保留的訊息是以前送出的，不可執行；訂閱時只要求 QoS 0。
    if (state_ >= SUBSCRIBING && !(header_ & (RETAINED | QOS))) request();
  } else if (type == CONNACK && state_ == GREETING && length_ == 2) {
    refused_ = in_[1];
    if (refused_) return close();
    state_ = SUBSCRIBING;
    start(SUBSCRIBE);
    putLength(1);  // 這個要求的編號
    putLength(topicSize_ + sizeof REQUEST - 1 + 1);
    for (uint8_t i = 0; i < topicSize_; i++) put(uint8_t(broker_.topic[i]));
    for (const char *c = REQUEST; *c; c++) put(uint8_t(*c));
    put(uint8_t('+'));
    put(uint8_t(0));
    finish();
  } else if (type == SUBACK && state_ == SUBSCRIBING && length_ == 3) {
    if (in_[2] & FAILURE) {
      refused_ = FAILURE;
      return close();
    }
    state_ = READY;
  } else if (type == PUBACK) {
    waiting_ = false;
  }
}

// 每個訊息是完整的封包，不可和其他訊息的片段接在一起。
void MqttLink::request() {
  const uint8_t front = topicSize_ + sizeof REQUEST - 1;
  if (length_ < 2) return;
  const uint16_t size = in_[0] << 8 | in_[1];
  if (size > length_ - 2 || size <= front || size - front > MAX_NAME) return;
  const uint8_t *topic = in_ + 2;
  if (memcmp(topic, broker_.topic, topicSize_) ||
      memcmp(topic + topicSize_, REQUEST, sizeof REQUEST - 1))
    return;
  nameSize_ = size - front;
  for (uint8_t i = 0; i < nameSize_; i++) {
    name_[i] = topic[front + i];
    if (!alphanumeric(name_[i])) return;
  }
  mailbox_.clear();
  for (uint32_t i = 2 + size; i < length_ && state_ != IDLE; i++)
    firmware_.receive(mailbox_, in_[i]);
}

void MqttLink::publish(const uint8_t *data, uint8_t size) {
  if (state_ == IDLE) return;
  start(PUBLISH);
  putLength(topicSize_ + sizeof REPLY - 1 + nameSize_);
  for (uint8_t i = 0; i < topicSize_; i++) put(uint8_t(broker_.topic[i]));
  for (const char *c = REPLY; *c; c++) put(uint8_t(*c));
  for (uint8_t i = 0; i < nameSize_; i++) put(uint8_t(name_[i]));
  while (size--) put(*data++);
  finish();
}

// 一次只有一個還沒有確認的訊息，因此網路恢復時不會接連送達累積的舊資料。要求代理伺服器保留，
// 和許多感測器相同；接收的一端須自行判斷新舊。
void MqttLink::publishSensor() {
  float value;
  if (waiting_ || !firmware_.sample(sensor_, value)) return;
  const uint64_t uptime = board_.microseconds() / 1000;
  const unsigned long millivolts = value * 1000 + 0.5f;
  const Info &info = firmware_.info();
  char text[160];
  count_++;
  snprintf(text, sizeof text,
           "{\"board\":\"%s\",\"firmware\":\"%s\",\"count\":%lu,\"uptime\":%lu.%03u,"
           "\"volts\":%lu.%03lu}",
           info.board, info.firmware, (unsigned long)count_, (unsigned long)(uptime / 1000),
           unsigned(uptime % 1000), millivolts / 1000, millivolts % 1000);
  start(PUBLISH | CONFIRMED | RETAINED);
  putLength(topicSize_ + sizeof SENSOR - 1);
  for (uint8_t i = 0; i < topicSize_; i++) put(uint8_t(broker_.topic[i]));
  for (const char *c = SENSOR; *c; c++) put(uint8_t(*c));
  putLength(1);  // 編號；同時只有一個還沒有確認，因此可以相同
  for (const char *c = text; *c; c++) put(uint8_t(*c));
  waiting_ = true;
  finish();
}

void MqttLink::close() {
  if (socket_ >= 0) ::close(socket_);
  socket_ = -1;
  state_ = IDLE;
  tried_ = now_ ? now_ : 1;
}

void MqttLink::put(const char *text) {
  putLength(strlen(text));
  while (*text) put(uint8_t(*text++));
}

void MqttLink::putLength(uint16_t size) {
  put(uint8_t(size >> 8));
  put(uint8_t(size));
}

// 加上種類與長度後送出。對方不讀取而放不下時關閉連線，不可等待，也不可只送出一部分。
void MqttLink::finish() {
  uint8_t *begin = out_ + FRONT;
  if (size_ > 127) *--begin = size_ >> 7;
  *--begin = (size_ & 0x7F) | (size_ > 127 ? 0x80 : 0);
  *--begin = type_;
  const int total = out_ + FRONT + size_ - begin;
  if (::send(socket_, begin, total, MSG_NOSIGNAL) != total) return close();
  sent_ = now_;
}

}  // namespace labcontrol

#endif
