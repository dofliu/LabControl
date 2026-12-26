// 以 simavr 執行編譯好的 Uno 韌體，供 test_firmware.py 以 ctypes 呼叫。
// 時間是模擬的時間，和電腦的速度無關；送入的位元組依鮑率 115200 的間隔到達。
#include <simavr/avr_adc.h>
#include <simavr/avr_ioport.h>
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>
#include <stdlib.h>

#define BYTE_CYCLES (16000000 * 10 / 115200)

typedef struct {
  avr_t *avr;
  uint8_t in[8192], out[8192];
  unsigned in_start, in_end, out_size;
  avr_cycle_count_t next;
} uno_t;

static void sent(struct avr_irq_t *irq, uint32_t value, void *param) {
  uno_t *uno = param;
  (void)irq;
  if (uno->out_size < sizeof uno->out) uno->out[uno->out_size++] = value;
}

static avr_irq_t *uart(uno_t *uno, int which) {
  return avr_io_getirq(uno->avr, AVR_IOCTL_UART_GETIRQ('0'), which);
}

uno_t *uno_new(const char *path) {
  elf_firmware_t firmware = {{0}};
  if (elf_read_firmware(path, &firmware)) return NULL;
  uno_t *uno = calloc(1, sizeof *uno);
  uno->avr = avr_make_mcu_by_name("atmega328p");
  avr_init(uno->avr);
  avr_load_firmware(uno->avr, &firmware);
  uno->avr->frequency = 16000000;
  uno->avr->vcc = uno->avr->avcc = uno->avr->aref = 5000;
  uno->avr->log = LOG_ERROR;
  uint32_t flags = 0;  // 不顯示內容，也不讓等待的迴圈休眠
  avr_ioctl(uno->avr, AVR_IOCTL_UART_SET_FLAGS('0'), &flags);
  avr_irq_register_notify(uart(uno, UART_IRQ_OUTPUT), sent, uno);
  return uno;
}

void uno_send(uno_t *uno, const uint8_t *data, unsigned size) {
  if (uno->in_start == uno->in_end) uno->in_start = uno->in_end = 0;
  while (size-- && uno->in_end < sizeof uno->in) uno->in[uno->in_end++] = *data++;
}

// 執行到經過這麼多微秒，或已送出一個完整的封包；傳回 0 代表晶片停止或當掉。
int uno_run(uno_t *uno, unsigned microseconds, int until_reply) {
  avr_t *avr = uno->avr;
  const avr_cycle_count_t end = avr->cycle + 16ull * microseconds;
  while (avr->cycle < end) {
    if (uno->in_start < uno->in_end && avr->cycle >= uno->next) {
      avr_raise_irq(uart(uno, UART_IRQ_INPUT), uno->in[uno->in_start++]);
      uno->next = avr->cycle + BYTE_CYCLES;
    }
    const int state = avr_run(avr);
    if (state == cpu_Done || state == cpu_Crashed) return 0;
    if (until_reply && uno->out_size > 1 && !uno->out[uno->out_size - 1]) break;
  }
  return 1;
}

unsigned uno_receive(uno_t *uno, uint8_t *out) {
  const unsigned size = uno->out_size;
  for (unsigned i = 0; i < size; i++) out[i] = uno->out[i];
  uno->out_size = 0;
  return size;
}

double uno_time(uno_t *uno) {
  return uno->avr->cycle / 16e6;
}
uint8_t uno_memory(uno_t *uno, unsigned address) {
  return uno->avr->data[address];
}
void uno_paint(uno_t *uno) {
  for (unsigned n = 0x100; n < 0x900; n++) uno->avr->data[n] = 0xA5;
}
void uno_reset(uno_t *uno) {
  avr_reset(uno->avr);
}

void uno_analog(uno_t *uno, int channel, unsigned millivolts) {
  avr_raise_irq(avr_io_getirq(uno->avr, AVR_IOCTL_ADC_GETIRQ, channel), millivolts);
}

void uno_digital(uno_t *uno, char port, int bit, int level) {
  avr_raise_irq(avr_io_getirq(uno->avr, AVR_IOCTL_IOPORT_GETIRQ(port), bit), level);
}
