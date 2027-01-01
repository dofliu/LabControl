// 以 simavr 執行編譯好的 Uno 韌體，供 test_firmware.py 以 ctypes 呼叫。
// 時間是模擬的時間，和電腦的速度無關；送入的位元組依鮑率 115200 的間隔到達。
#include <simavr/avr_adc.h>
#include <simavr/avr_ioport.h>
#include <simavr/avr_timer.h>
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>
#include <stdlib.h>
#include <string.h>

#define BYTE_CYCLES (16000000 * 10 / 115200)

typedef struct {
  avr_t *avr;
  avr_timer_t *timer1;
  uint8_t in[8192], out[8192];
  unsigned in_start, in_end, out_size;
  avr_cycle_count_t next;
  struct {
    avr_cycle_count_t cycle;
    uint8_t pin, level;
  } edges[4096];
  unsigned edge_count;
  uint8_t levels[2];
  const uint32_t *steps;  // 每次變化的時刻（週期），依序改變 D2 與 D3
  const uint8_t *phases;
  unsigned step, step_count;
} uno_t;

static void sent(struct avr_irq_t *irq, uint32_t value, void *param) {
  uno_t *uno = param;
  (void)irq;
  if (uno->out_size < sizeof uno->out) uno->out[uno->out_size++] = value;
}

// 腳位 9 與 10（PB1、PB2）每次改變電位的時刻。
static void edge(uno_t *uno, uint8_t pin, uint32_t value) {
  if (uno->edge_count == sizeof uno->edges / sizeof *uno->edges) return;
  if (uno->levels[pin - 9] == value) return;
  uno->levels[pin - 9] = value;
  uno->edges[uno->edge_count].cycle = uno->avr->cycle;
  uno->edges[uno->edge_count].pin = pin;
  uno->edges[uno->edge_count++].level = value;
}
// 依資料手冊，比較輸出啟用時腳位由計時器驅動，寫入同一個埠的其他腳位不會改變它。simavr 1.6
// 沒有區分兩者，寫入 D8 到 D13 會被當成脈波提早結束，因此依目前的驅動者選擇來源。
static int by_timer(uno_t *uno, uint8_t pin) {
  const uint8_t control = uno->avr->data[0x80];  // TCCR1A
  return control & (pin == 9 ? 0x80 : 0x20);     // COM1A1、COM1B1
}
static void port9(struct avr_irq_t *irq, uint32_t value, void *param) {
  (void)irq;
  if (!by_timer(param, 9)) edge(param, 9, value & 1);
}
static void port10(struct avr_irq_t *irq, uint32_t value, void *param) {
  (void)irq;
  if (!by_timer(param, 10)) edge(param, 10, value & 1);
}
static void timer9(struct avr_irq_t *irq, uint32_t value, void *param) {
  (void)irq;
  if (by_timer(param, 9)) edge(param, 9, value & 1);
}
static void timer10(struct avr_irq_t *irq, uint32_t value, void *param) {
  (void)irq;
  if (by_timer(param, 10)) edge(param, 10, value & 1);
}

static avr_irq_t *uart(uno_t *uno, int which) {
  return avr_io_getirq(uno->avr, AVR_IOCTL_UART_GETIRQ('0'), which);
}

static avr_timer_t *timer1(avr_t *avr) {
  for (avr_io_t *io = avr->io_port; io; io = io->next)
    if (!strcmp(io->kind, "timer") && ((avr_timer_t *)io)->name == '1') return (avr_timer_t *)io;
  return NULL;
}

// simavr 1.6 在以 ICR1 為上限的 PWM 模式（伺服使用）中，忽略之後寫入的 OCR1A 與 OCR1B。
// 依資料手冊補上：新的值由下一個週期開始使用。這一個週期的比對已經排定，因此不受影響。
static void use_compare(uno_t *uno) {
  avr_timer_t *timer = uno->timer1;
  if (timer->wgm_op_mode_kind != avr_timer_wgm_pwm || timer->mode.top != avr_timer_wgm_reg_icr)
    return;
  for (int i = 0; i < 2; i++) {
    avr_timer_comp_t *compare = &timer->comp[i];
    const uint8_t *data = uno->avr->data;
    compare->comp_cycles =
        timer->cs_div_value * (1 + (data[compare->r_ocr] | data[compare->r_ocrh] << 8));
  }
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
  uno->timer1 = timer1(uno->avr);
  uno->avr->log = LOG_ERROR;
  uint32_t flags = 0;  // 不顯示內容，也不讓等待的迴圈休眠
  avr_ioctl(uno->avr, AVR_IOCTL_UART_SET_FLAGS('0'), &flags);
  avr_irq_register_notify(uart(uno, UART_IRQ_OUTPUT), sent, uno);
  avr_irq_t *port = avr_io_getirq(uno->avr, AVR_IOCTL_IOPORT_GETIRQ('B'), 0);
  avr_irq_register_notify(port + 1, port9, uno);
  avr_irq_register_notify(port + 2, port10, uno);
  avr_irq_t *compare = avr_io_getirq(uno->avr, AVR_IOCTL_TIMER_GETIRQ('1'), TIMER_IRQ_OUT_COMP);
  avr_irq_register_notify(compare, timer9, uno);
  avr_irq_register_notify(compare + 1, timer10, uno);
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
    while (uno->step < uno->step_count && avr->cycle >= uno->steps[uno->step]) {
      avr_irq_t *port = avr_io_getirq(avr, AVR_IOCTL_IOPORT_GETIRQ('D'), 0);
      const uint8_t phase = uno->phases[uno->step++];
      // simavr 在同一個埠的輸出改變時，會把有上拉電阻的輸入改回高電位；指定外部的電位以避免。
      avr_ioport_external_t driven = {.name = 'D', .mask = 0xC, .value = phase << 2};
      avr_ioctl(avr, AVR_IOCTL_IOPORT_SET_EXTERNAL('D'), &driven);
      avr_raise_irq(port + 2, phase & 1);
      avr_raise_irq(port + 3, phase >> 1);
    }
    use_compare(uno);
    const int state = avr_run(avr);
    if (state == cpu_Done || state == cpu_Crashed) return 0;
    if (until_reply && uno->out_size > 1 && !uno->out[uno->out_size - 1]) break;
  }
  return 1;
}

// 排定編碼器的電位：時刻（週期）與 A（位元 0）、B（位元 1）。陣列須保留到結束。
void uno_encoder(uno_t *uno, const uint32_t *cycles, const uint8_t *phases, unsigned count) {
  uno->steps = cycles;
  uno->phases = phases;
  uno->step = 0;
  uno->step_count = count;
}
unsigned uno_encoder_left(uno_t *uno) {
  return uno->step_count - uno->step;
}

unsigned uno_receive(uno_t *uno, uint8_t *out) {
  const unsigned size = uno->out_size;
  for (unsigned i = 0; i < size; i++) out[i] = uno->out[i];
  uno->out_size = 0;
  return size;
}

// 取出累積的電位變化：時刻（秒）、腳位與新的電位。
unsigned uno_edges(uno_t *uno, double *times, uint8_t *pins, uint8_t *levels) {
  const unsigned count = uno->edge_count;
  for (unsigned i = 0; i < count; i++) {
    times[i] = uno->edges[i].cycle / 16e6;
    pins[i] = uno->edges[i].pin;
    levels[i] = uno->edges[i].level;
  }
  uno->edge_count = 0;
  return count;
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
