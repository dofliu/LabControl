#include "firmware.h"

#include <string.h>

namespace labcontrol {

namespace {

enum Message : uint8_t {
  HELLO = 1,
  DESCRIBE = 2,
  SETUP = 3,
  READ = 4,
  WRITE = 5,
  CONTROLLER = 6,
  RESET = 7,
  STEP = 8,
};
const uint8_t REPLY = 0x80;
const uint8_t REJECT = 0xFF;

enum Reject : uint8_t {
  ACCEPTED = 0,
  BAD_VERSION = 1,
  BAD_TYPE = 2,
  BAD_SESSION = 3,
  BAD_PAYLOAD = 4,
  BAD_CHANNEL = 5,
  BAD_VALUE = 6,
  WATCHDOG = 7,
  BAD_CONTROLLER = 8,
  BAD_STEP = 9,
  BAD_RESULT = 10,
  BAD_CONFLICT = 11,
};

const uint8_t ITEM_SIZE = 5;  // 通道編號與單精度數值

uint32_t crc32(const uint8_t *data, uint8_t size) {
  uint32_t crc = 0xFFFFFFFF;
  while (size--) {
    crc ^= *data++;
    for (uint8_t bit = 0; bit < 8; bit++) crc = (crc >> 1) ^ (crc & 1 ? 0xEDB88320 : 0);
  }
  return ~crc;
}

uint32_t load32(const uint8_t *data) {
  uint32_t value = 0;
  for (uint8_t i = 4; i--;) value = value << 8 | data[i];
  return value;
}

void store32(uint8_t *data, uint32_t value) {
  for (uint8_t i = 0; i < 4; i++, value >>= 8) data[i] = value;
}

float loadFloat(const uint8_t *data) {
  static_assert(sizeof(float) == 4, "協定使用單精度");
  uint32_t bits = load32(data);
  float value;
  memcpy(&value, &bits, 4);
  return value;
}

bool finite(float value) {
  uint32_t bits;
  memcpy(&bits, &value, 4);
  return (bits & 0x7F800000) != 0x7F800000;
}

// 就地還原 COBS；傳回長度，格式不符時傳回 0。
uint8_t unstuff(uint8_t *data, uint8_t size) {
  uint8_t length = 0;
  uint8_t position = 0;
  while (position < size) {
    uint8_t code = data[position];
    if (code > size - position) return 0;
    if (position) data[length++] = 0;
    for (uint8_t i = 1; i < code; i++) data[length++] = data[position + i];
    position += code;
  }
  return length;
}

// 通道與數值的清單中是否有這個通道。
bool listed(const uint8_t *items, uint8_t size, uint8_t index) {
  for (uint8_t i = 0; i < size; i += ITEM_SIZE)
    if (items[i] == index) return true;
  return false;
}

// 通道與數值的清單：長度須是整數個，而且通道不可重複。
bool wellFormed(const uint8_t *items, uint8_t size) {
  if (size % ITEM_SIZE) return false;
  for (uint8_t i = 0; i < size; i += ITEM_SIZE)
    for (uint8_t j = 0; j < i; j += ITEM_SIZE)
      if (items[i] == items[j]) return false;
  return true;
}

}  // namespace

// 封包

void Firmware::receive(uint8_t byte) {
  if (byte) {
    if (received_ < sizeof in_)
      in_[received_++] = byte;
    else
      overflow_ = true;  // 不可能是封包，略過到下一個分隔
    return;
  }
  poll();  // 先檢查：過期之後才到的寫入不可算數
  uint8_t size = overflow_ ? 0 : unstuff(in_, received_);
  received_ = 0;
  overflow_ = false;
  if (size < HEADER_SIZE + 4) return;
  size -= 4;
  if (crc32(in_, size) == load32(in_ + size)) handle(size - HEADER_SIZE);
}

void Firmware::reply(uint8_t type, uint32_t session, uint32_t sequence) {
  out_[0] = PROTOCOL_VERSION;
  out_[1] = type;
  store32(out_ + 2, session);
  store32(out_ + 6, sequence);
  uint8_t size = HEADER_SIZE + length_;
  store32(out_ + size, crc32(out_, size));
  size += 4;

  // COBS：每一段不含 0 的資料前面放長度加 1。
  const uint8_t delimiter = 0;
  board_.send(&delimiter, 1);
  for (uint8_t start = 0;;) {
    uint8_t end = start;
    while (end < size && out_[end]) end++;
    uint8_t code = end - start + 1;
    board_.send(&code, 1);
    if (end > start) board_.send(out_ + start, end - start);
    if (end == size) break;
    start = end + 1;
  }
  board_.send(&delimiter, 1);
}

void Firmware::putFloat(float value) {
  uint32_t bits;
  memcpy(&bits, &value, 4);
  putInteger(bits);
}

void Firmware::putInteger(uint32_t value) {
  store32(out_ + HEADER_SIZE + length_, value);
  length_ += 4;
}

void Firmware::putText(const char *text) {
  put(strlen(text));
  while (*text) put(*text++);
}

// 連線

void Firmware::handle(uint8_t size) {
  uint8_t type = in_[1];
  uint32_t session = load32(in_ + 2);
  uint32_t sequence = load32(in_ + 6);
  length_ = 0;

  if (type >= REPLY) return;  // 不回應「回應」，避免兩端互相觸發
  if (in_[0] != PROTOCOL_VERSION) {
    put(BAD_VERSION);
    return reply(REJECT, session, sequence);
  }
  if (type == HELLO) {
    put(info_.count);
    putText(info_.board);
    putText(info_.firmware);
    return reply(HELLO | REPLY, offer(sequence), sequence);
  }
  if (!recognized(session)) {
    put(BAD_SESSION);
    return reply(REJECT, session, sequence);
  }
  if (sequence <= sequence_) return;  // 重複或較晚到達的舊要求
  sequence_ = sequence;

  uint8_t refused = execute(type, in_ + HEADER_SIZE, size);
  if (refused) {
    length_ = 0;
    put(refused);
  }
  reply(refused ? REJECT : type | REPLY, session, sequence);
}

// 配給新的連線代碼；相同的亂數是重送，配給相同的代碼。
uint32_t Firmware::offer(uint32_t nonce) {
  if (!offered_ || offerNonce_ != nonce) {
    if (++token_ == 0) token_ = 1;
    offered_ = true;
    offerNonce_ = nonce;
    offerSession_ = token_;
  }
  return offerSession_;
}

// 第一次使用新的代碼時才取代先前的連線，因此延遲的 HELLO 不會中斷使用中的連線。
bool Firmware::recognized(uint32_t session) {
  if (offered_ && session == offerSession_) {
    session_ = session;
    sequence_ = 0;
    offered_ = false;
    phase_ = UNSET;  // 不可接續其他程式留下的狀態
  }
  return session == session_ && session != 0;
}

// 要求：傳回 0 代表接受，否則是拒絕的原因。

uint8_t Firmware::execute(uint8_t type, const uint8_t *data, uint8_t size) {
  switch (type) {
    case DESCRIBE:
      return describe(data, size);
    case SETUP:
      return setup(data, size);
    case READ:
      return read(data, size);
    case WRITE:
      return write(data, size);
    case CONTROLLER:
      return describeController(size);
    case RESET:
      return resetController(data, size);
    case STEP:
      return step(data, size);
    default:
      return BAD_TYPE;
  }
}

uint8_t Firmware::describe(const uint8_t *data, uint8_t size) {
  if (size != 1) return BAD_PAYLOAD;
  if (data[0] >= info_.count) return BAD_CHANNEL;
  const Channel &channel = info_.channels[data[0]];
  const bool analog = channel.type == ANALOG_IN || channel.type == ANALOG_OUT;
  const bool servo = channel.type == SERVO_OUT;
  const bool counter = channel.type == COUNTER_IN;
  put(analog ? 0 : channel.type == PWM_OUT ? 2 : servo ? 3 : counter ? 4 : 1);
  put(channel.output());
  if (counter) {  // 下限，以及上限減下限
    const uint32_t half = uint32_t(1) << (info_.counterBits - 1);
    putInteger(~half + 1);
    putInteger(half - 1 + half);
  } else {
    putFloat(servo ? SERVO_MINIMUM : 0);
    putFloat(servo ? SERVO_MAXIMUM : analog ? info_.analogMaximum : 1);
  }

  char text[16];  // 兩支腳位的名稱與中間的加號
  char *end = text;
  if (channel.type == PWM_OUT) {
    *end++ = 'P';
    *end++ = 'W';
    *end++ = 'M';
  } else if (servo) {
    strcpy(end, "SERVO");
    end += 5;
  } else if (counter) {
    strcpy(end, "CNT");
    end += 3;
  } else {
    *end++ = analog ? 'A' : 'D';
    *end++ = channel.output() ? 'O' : 'I';
  }
  if (channel.number >= 100) *end++ = '0' + channel.number / 100;
  if (channel.number >= 10) *end++ = '0' + channel.number / 10 % 10;
  *end++ = '0' + channel.number % 10;
  *end = 0;
  putText(text);
  putText(analog ? "V" : channel.type == PWM_OUT || counter ? "1" : servo ? "s" : "");
  board_.pinName(channel.pin, text);
  if (counter) {
    end = text + strlen(text);
    *end++ = '+';
    board_.pinName(channel.second, end);
  }
  putText(text);
  return ACCEPTED;
}

uint8_t Firmware::setup(const uint8_t *data, uint8_t size) {
  if (size < 2 || !wellFormed(data + 2, size - 2)) return BAD_PAYLOAD;
  const uint16_t milliseconds = data[0] | uint16_t(data[1]) << 8;
  if (!milliseconds) return BAD_VALUE;
  const uint8_t *items = data + 2;
  size -= 2;
  // 先檢查全部的內容，有任何錯誤時不改變目前的設定。
  for (uint8_t i = 0; i < size; i += ITEM_SIZE) {
    if (items[i] >= info_.count) return BAD_CHANNEL;
    const Channel &channel = info_.channels[items[i]];
    for (uint8_t j = 0; j < i; j += ITEM_SIZE) {
      const Channel &other = info_.channels[items[j]];
      if (other.overlaps(channel)) return BAD_CHANNEL;
      if (info_.conflict(other, channel)) return BAD_CONFLICT;
    }
    const float safe = loadFloat(items + i + 1);
    if (channel.output() ? !valid(channel, safe) : safe != 0) return BAD_VALUE;
  }

  // 先前的輸出停在原本的安全值；新的腳位等到第一次寫入才驅動。
  park();
  for (uint8_t i = 0; i < info_.count; i++) {
    const bool counting = selected_[i] && info_.channels[i].type == COUNTER_IN;
    if (counting && !listed(items, size, i)) board_.release(info_.channels[i]);
    selected_[i] = false;
    if (drive_[i] == DRIVEN) drive_[i] = PARKED;
  }
  for (uint8_t i = 0; i < size; i += ITEM_SIZE) {
    selected_[items[i]] = true;
    safe_[items[i]] = loadFloat(items + i + 1);
  }
  // 腳位或它使用的硬體改為其他用途時，先停止原本的輸出。
  for (uint8_t i = 0; i < info_.count; i++) {
    if (drive_[i] == IDLE || selected_[i]) continue;
    for (uint8_t j = 0; j < size; j += ITEM_SIZE) {
      const Channel &wanted = info_.channels[items[j]];
      if (!wanted.overlaps(info_.channels[i]) && !info_.conflict(wanted, info_.channels[i]))
        continue;
      board_.release(info_.channels[i]);
      drive_[i] = IDLE;
      break;
    }
  }
  for (uint8_t i = 0; i < size; i += ITEM_SIZE) {
    const Channel &channel = info_.channels[items[i]];
    if (!channel.output()) board_.prepareInput(channel);
  }
  watchdog_ = milliseconds * 1000UL;
  tripped_ = false;
  return ACCEPTED;
}

uint8_t Firmware::read(const uint8_t *data, uint8_t size) {
  if (size > MAX_READ) return BAD_PAYLOAD;
  for (uint8_t i = 0; i < size; i++)
    if (!usable(data[i], false)) return BAD_CHANNEL;
  const uint64_t now = board_.microseconds();
  for (uint8_t i = 0; i < 8; i++) put(now >> (8 * i));
  for (uint8_t i = 0; i < size; i++) {
    const Channel &channel = info_.channels[data[i]];
    if (channel.type == COUNTER_IN) {
      const uint32_t count = board_.count(channel);
      putInteger(info_.counterBits == 16 ? uint32_t(int32_t(int16_t(count))) : count);
      continue;
    }
    float value = board_.read(channel);
    const float maximum = channel.type == ANALOG_IN ? info_.analogMaximum : 1;
    if (value < 0) value = 0;
    if (value > maximum) value = maximum;
    putFloat(value);
  }
  return ACCEPTED;
}

uint8_t Firmware::write(const uint8_t *data, uint8_t size) {
  if (!size || !wellFormed(data, size)) return BAD_PAYLOAD;
  bool safe = true;
  for (uint8_t i = 0; i < size; i += ITEM_SIZE) {
    if (!usable(data[i], true)) return BAD_CHANNEL;
    const float value = loadFloat(data + i + 1);
    if (!valid(info_.channels[data[i]], value)) return BAD_VALUE;
    if (value != safe_[data[i]]) safe = false;
  }
  if (tripped_) {
    // 只有把全部輸出都確認為安全值，才能恢復接受命令。
    for (uint8_t i = 0; i < info_.count; i++) {
      if (drive_[i] != DRIVEN) continue;
      if (!listed(data, size, i)) safe = false;
    }
    if (!safe) return WATCHDOG;
    tripped_ = false;
  }
  for (uint8_t i = 0; i < size; i += ITEM_SIZE) {
    const uint8_t index = data[i];
    value_[index] = loadFloat(data + i + 1);
    board_.write(info_.channels[index], value_[index], drive_[index] == IDLE);
    drive_[index] = DRIVEN;
  }
  written_ = board_.microseconds();
  return ACCEPTED;
}

// 控制器

static_assert(sizeof(controller::Real) == 4, "協定使用單精度，控制板不可改用其他的 LC_REAL");

uint8_t Firmware::describeController(uint8_t size) {
  if (size) return BAD_PAYLOAD;
  put(controller::kInputs);
  put(controller::kOutputs);
  for (uint8_t i = 0; i < 4; i++) put(controller::kId >> (8 * i));
  return ACCEPTED;
}

uint8_t Firmware::resetController(const uint8_t *data, uint8_t size) {
  if (size != 4) return BAD_PAYLOAD;
  if (!controller::kOutputs || controller::kOutputs > MAX_OUTPUTS ||
      load32(data) != controller::kId)
    return BAD_CONTROLLER;
  controller::reset();
  phase_ = READY;
  next_ = 0;
  return ACCEPTED;
}

uint8_t Firmware::step(const uint8_t *data, uint8_t size) {
  if (size != 4 + 4 * controller::kInputs) return BAD_PAYLOAD;  // 因此輸入不會超過 MAX_INPUTS
  if (phase_ == FAILED) return BAD_RESULT;
  const uint32_t number = load32(data);
  // 上一步的回應遺失時，電腦以相同的步數重送：傳回原來的結果，不再計算一次。
  const bool repeated = next_ && number == next_ - 1;
  if (phase_ != READY || (!repeated && number != next_)) return BAD_STEP;
  if (!repeated) {
    controller::Real inputs[MAX_INPUTS];
    for (uint8_t i = 0; i < controller::kInputs; i++) {
      inputs[i] = loadFloat(data + 4 + 4 * i);
      if (!finite(inputs[i])) return BAD_VALUE;
    }
    controller::step(inputs, results_);
    next_++;
    for (uint8_t i = 0; i < controller::kOutputs; i++) {
      if (finite(results_[i])) continue;
      phase_ = FAILED;  // 狀態可能已經不正確，須重設才能繼續
      return BAD_RESULT;
    }
  }
  for (uint8_t i = 0; i < controller::kOutputs; i++) putFloat(results_[i]);
  return ACCEPTED;
}

bool Firmware::usable(uint8_t index, bool output) const {
  return index < info_.count && selected_[index] && info_.channels[index].output() == output;
}

bool Firmware::valid(const Channel &channel, float value) const {
  if (channel.type == DIGITAL_OUT) return value == 0 || value == 1;
  if (channel.type == SERVO_OUT)
    return value == 0 || (value >= SERVO_MINIMUM && value <= SERVO_MAXIMUM);
  // NaN 的比較結果都是假，因此也會拒絕。
  return value >= 0 && value <= (channel.type == PWM_OUT ? 1 : info_.analogMaximum);
}

// 看門狗

void Firmware::poll() {
  bool unsafe = false;
  for (uint8_t i = 0; i < info_.count; i++) unsafe |= drive_[i] == DRIVEN && value_[i] != safe_[i];
  if (unsafe && board_.microseconds() - written_ >= watchdog_) {
    park();
    tripped_ = true;
  }
}

void Firmware::park() {
  for (uint8_t i = 0; i < info_.count; i++) {
    if (drive_[i] != DRIVEN || value_[i] == safe_[i]) continue;
    value_[i] = safe_[i];
    board_.write(info_.channels[i], value_[i], false);
  }
}

// 開機次數

uint32_t countBoot(Storage &storage) {
  uint32_t last = 0;
  for (uint8_t slot = 0; slot < BOOT_SLOTS; slot++) {
    uint8_t data[4];
    for (uint8_t i = 0; i < 4; i++) data[i] = storage.load(slot * 4 + i);
    // 全部是 0 或 0xFF（沒有寫過）時，檢查碼不符。
    if (data[3] != uint8_t(~(data[0] ^ data[1] ^ data[2]))) continue;
    data[3] = 0;
    const uint32_t count = load32(data);
    if (count > last) last = count;
  }
  const uint32_t count = (last + 1) & 0xFFFFFF;
  uint8_t data[4];
  store32(data, count);
  data[3] = ~(data[0] ^ data[1] ^ data[2]);
  for (uint8_t i = 0; i < 4; i++) storage.store(count % BOOT_SLOTS * 4 + i, data[i]);
  return count;
}

}  // namespace labcontrol
