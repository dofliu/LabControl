// LabControl 控制板韌體。協定見 docs/PROTOCOL.md，燒錄方式見 docs/FIRMWARE.md。
//
// 尚未實機驗證。開機後不驅動任何腳位，直到電腦完成設定並送出命令；太久沒有收到命令時，
// 輸出自行回到安全值。這些保護都不能取代實體的急停開關。
#include "board.h"

static ArduinoBoard board;
static labcontrol::Firmware firmware(board, LC_INFO);

void setup() {
  firmware.begin(bootSalt());
  Serial.begin(115200);
  startHardwareWatchdog();
}

void loop() {
  feedHardwareWatchdog();
  board.poll();
  firmware.poll();
  // 一次只處理一個位元組，資料持續送來時仍會檢查看門狗。
  if (Serial.available() > 0) firmware.receive(Serial.read());
}
