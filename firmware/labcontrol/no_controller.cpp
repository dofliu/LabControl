// 沒有加入控制器程式時使用的預設內容，讓韌體仍可編譯與使用。
//
// weak：把 labcontrol controller 指令產生的 controller.cpp 放進同一個資料夾時，連結時改用它的
// 內容，不需要修改或刪除這個檔案。
#include "controller.h"

namespace labcontrol {
namespace controller {

#define LC_WEAK __attribute__((weak))

extern LC_WEAK const uint32_t kId;
extern LC_WEAK const uint8_t kInputs;
extern LC_WEAK const uint8_t kOutputs;

const uint32_t kId = 0;
const uint8_t kInputs = 0;
const uint8_t kOutputs = 0;  // 0 代表沒有控制器
LC_WEAK void reset() {}
LC_WEAK void step(const Real *, Real *) {}

}  // namespace controller
}  // namespace labcontrol
