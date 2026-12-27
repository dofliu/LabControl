// 把韌體的核心編譯成電腦上的函式庫，供 test_firmware.py 以 ctypes 呼叫。
//
// 腳位由記憶體模擬，並檢查操作的順序：沒有設定成輸出就寫入、重複設定或同一支腳位有兩種用途，
// 都計入 violations。ARDUINO_AVR_UNO 等巨集決定使用 config.h 的哪一份清單。
#include "../../firmware/labcontrol/config.h"

using namespace labcontrol;

namespace {

class Host : public Board {
 public:
  uint64_t now = 0;
  float inputs[MAX_CHANNELS] = {};  // 依通道而不是腳位，因為類比與數位可以共用腳位
  float outputs[256] = {};
  const Channel *driving[256] = {};
  uint8_t sent[4096];
  size_t length = 0;
  int violations = 0;

  uint64_t microseconds() override { return now; }
  void send(const uint8_t *data, uint8_t size) override {
    while (size-- && length < sizeof sent) sent[length++] = *data++;
  }
  void pinName(uint8_t pin, char *text) override {
    *text++ = 'P';
    if (pin >= 10) *text++ = '0' + pin / 10;
    *text++ = '0' + pin % 10;
    *text = 0;
  }
  void prepareInput(const Channel &channel) override {
    violations += channel.output() || driving[channel.pin];
  }
  float read(const Channel &channel) override {
    violations += channel.output() || driving[channel.pin];
    return inputs[&channel - LC_CHANNELS];
  }
  void write(const Channel &channel, float value, bool first) override {
    violations += !channel.output() || driving[channel.pin] != (first ? nullptr : &channel);
    driving[channel.pin] = &channel;
    for (const Channel *other : driving) violations += other && LC_CONFLICT(channel, *other);
    outputs[channel.pin] = value;
  }
  void release(const Channel &channel) override {
    violations += driving[channel.pin] != &channel;
    driving[channel.pin] = nullptr;
  }
};

struct Instance {
  Host host;
  Firmware firmware{host, LC_INFO};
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

size_t lc_receive(Instance *instance, const uint8_t *data, size_t size, uint8_t *out) {
  instance->host.length = 0;
  while (size--) instance->firmware.receive(*data++);
  for (size_t i = 0; i < instance->host.length; i++) out[i] = instance->host.sent[i];
  return instance->host.length;
}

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
