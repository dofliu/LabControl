// 把韌體的核心編譯成電腦上的函式庫，供 test_firmware.py 以 ctypes 呼叫。
//
// 腳位由記憶體模擬，並檢查操作的順序：沒有設定成輸出就寫入、重複設定或同一支腳位有兩種用途，
// 都計入 violations。ARDUINO_AVR_UNO 等巨集決定使用 config.h 的哪一份清單。
#include <string.h>

#include "../../firmware/labcontrol/config.h"
#include "../../firmware/labcontrol/lan_server.h"
#include "../../firmware/labcontrol/lc_sha256.h"
#include "../../firmware/labcontrol/mqtt_link.h"

using namespace labcontrol;

namespace {

class Host : public Board {
 public:
  uint64_t now = 0;
  float inputs[MAX_CHANNELS] = {};  // 依通道而不是腳位，因為類比與數位可以共用腳位
  float outputs[256] = {};
  const Channel *driving[256] = {};
  const Channel *counting[256] = {};  // 使用中的計數通道，兩支腳位都記錄
  uint32_t counts[MAX_CHANNELS] = {};
  int violations = 0;
#if LC_IDENTITY
  uint8_t nonces = 0;  // 第幾個亂數；內容可以預測，和 Python 的參考實作使用相同的值
  void random(uint8_t *data, uint8_t size) override {
    nonces++;
    for (uint8_t i = 0; i < size; i++) data[i] = nonces + i;
  }
#endif

  uint64_t microseconds() override { return now; }
  void pinName(uint8_t pin, char *text) override {
    *text++ = 'P';
    if (pin >= 10) *text++ = '0' + pin / 10;
    *text++ = '0' + pin % 10;
    *text = 0;
  }
  void prepareInput(const Channel &channel) override {
    violations += channel.output() || driving[channel.pin];
    const Channel *counter = channel.type == COUNTER_IN ? &channel : nullptr;
    if (counting[channel.pin] != counter) violations += !counter || counting[channel.pin];
    if (!counter) return;
    violations += driving[channel.second] != nullptr;
    counting[channel.pin] = counting[channel.second] = counter;
  }
  float read(const Channel &channel) override {
    violations += channel.output() || channel.type == COUNTER_IN || driving[channel.pin];
    return inputs[&channel - LC_CHANNELS];
  }
  uint32_t count(const Channel &channel) override {
    violations += counting[channel.pin] != &channel || counting[channel.second] != &channel;
    return counts[&channel - LC_CHANNELS];
  }
  void write(const Channel &channel, float value, bool first) override {
    violations += !channel.output() || driving[channel.pin] != (first ? nullptr : &channel);
    violations += counting[channel.pin] != nullptr;
    driving[channel.pin] = &channel;
    for (const Channel *other : driving) violations += other && LC_CONFLICT(channel, *other);
    outputs[channel.pin] = value;
  }
  void release(const Channel &channel) override {
    if (channel.type == COUNTER_IN) {
      violations += counting[channel.pin] != &channel || counting[channel.second] != &channel;
      counting[channel.pin] = counting[channel.second] = nullptr;
      return;
    }
    violations += driving[channel.pin] != &channel;
    driving[channel.pin] = nullptr;
  }
};

// 記錄送回這個來源的內容。
class Wire : public Link {
 public:
  using Link::Link;
  uint8_t sent[4096];
  size_t length = 0;
  void send(const uint8_t *data, uint8_t size) override {
    while (size-- && length < sizeof sent) sent[length++] = *data++;
  }
};

struct Instance {
  Host host;
  Firmware firmware{host, LC_INFO};
  Wire wires[3] = {Wire(false), Wire(true), Wire(true)};  // USB 與兩個網路連線
#if LC_IDENTITY
  char key[80];
  LanServer server{firmware};
  MqttLink mqtt{firmware, host};
  char broker[4][80];
#endif
};

struct Memory : Storage {
  uint8_t *data;
  int writes;  // 剩下幾次寫入之後斷電
  uint8_t load(uint8_t address) override { return data[address]; }
  void store(uint8_t address, uint8_t value) override {
    if (writes-- > 0) data[address] = value;
  }
};

}  // namespace

extern "C" {

Instance *lc_new(uint32_t salt) {
  Instance *instance = new Instance;
  instance->firmware.begin(salt);
  return instance;
}
void lc_delete(Instance *instance) {
  delete instance;
}
void lc_time(Instance *instance, uint64_t microseconds) {
  instance->host.now = microseconds;
}
void lc_poll(Instance *instance) {
  instance->firmware.poll();
}
bool lc_tripped(Instance *instance) {
  return instance->firmware.tripped();
}
int lc_violations(Instance *instance) {
  return instance->host.violations;
}
void lc_input(Instance *instance, uint8_t index, float value) {
  instance->host.inputs[index] = value;
}
void lc_count(Instance *instance, uint8_t index, uint32_t value) {
  instance->host.counts[index] = value;
}
// 目前在計數的通道（以位元表示），和選用的通道比對。
uint64_t lc_counting(Instance *instance) {
  uint64_t found = 0;
  for (const Channel *channel : instance->host.counting)
    if (channel) found |= uint64_t(1) << (channel - LC_CHANNELS);
  return found;
}
uint8_t lc_phase(bool a, bool b) {
  return quadraturePhase(a, b);
}
int8_t lc_step(uint8_t from, uint8_t to) {
  return quadratureStep(from, to);
}
int32_t lc_change(int32_t last, int32_t value, int32_t limit) {
  return counterChange(last, value, limit);
}

size_t lc_receive(Instance *instance, uint8_t which, const uint8_t *data, size_t size,
                  uint8_t *out) {
  Wire &wire = instance->wires[which];
  for (Wire &each : instance->wires) each.length = 0;
  while (size--) instance->firmware.receive(wire, *data++);
  for (Wire &each : instance->wires) instance->host.violations += &each != &wire && each.length;
  for (size_t i = 0; i < wire.length; i++) out[i] = wire.sent[i];
  return wire.length;
}

#if LC_IDENTITY
bool lc_secure(Instance *instance, const char *key) {
  strncpy(instance->key, key, sizeof instance->key - 1);
  return instance->firmware.secure(instance->key);
}
bool lc_serve(Instance *instance, uint16_t port) {
  return instance->server.poll(port);
}
bool lc_mqtt_begin(Instance *instance, const char *host, uint16_t port, const char *user,
                   const char *password, const char *topic) {
  static uint8_t boards = 0;  // 亂數不同時，連到代理伺服器的代號才不同
  instance->host.nonces = boards += 50;
  const char *texts[] = {host, user, password, topic};
  for (uint8_t i = 0; i < 4; i++) {
    instance->broker[i][79] = 0;
    strncpy(instance->broker[i], texts[i], 79);
  }
  return instance->mqtt.begin(
      {instance->broker[0], port, instance->broker[1], instance->broker[2], instance->broker[3]});
}
void lc_mqtt_report(Instance *instance, int gpio, uint32_t period) {
  instance->mqtt.report(analogIndex(LC_CHANNELS, LC_CHANNEL_COUNT, gpio), period);
}
bool lc_sample(Instance *instance, uint8_t index, float *value) {
  return instance->firmware.sample(index, *value);
}
uint8_t lc_mqtt_poll(Instance *instance, uint32_t milliseconds) {
  instance->mqtt.poll(milliseconds);
  return instance->mqtt.state();
}
// 中斷連線而不讀取還沒有處理的資料。
void lc_mqtt_close(Instance *instance) {
  instance->mqtt.close();
}
uint8_t lc_mqtt_refused(Instance *instance) {
  return instance->mqtt.refused();
}
void lc_hmac(const uint8_t *key, uint8_t size, const uint8_t *data, size_t length, uint8_t *out) {
  Hmac hmac(key, size);
  hmac.add(data, length);
  hmac.finish(out);
}
#endif

// 這個通道正在驅動腳位時傳回 true。
bool lc_output(Instance *instance, uint8_t index, float *value) {
  const Channel &channel = LC_CHANNELS[index];
  *value = instance->host.outputs[channel.pin];
  return instance->host.driving[channel.pin] == &channel;
}

uint32_t lc_boot(uint8_t *data, int writes) {
  Memory memory;
  memory.data = data;
  memory.writes = writes;
  return countBoot(memory);
}
}
