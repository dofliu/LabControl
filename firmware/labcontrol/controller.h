// 由 labcontrol controller 指令產生的控制器程式（controller.cpp）所實作的介面。
//
// 不使用 Arduino 的函式，因此同一份程式可以在電腦上編譯與測試。韌體收到 STEP 要求時呼叫它；
// 沒有 controller.cpp 時使用 no_controller.cpp。
#pragma once

#include <stdint.h>

// 控制板使用單精度。電腦上的測試定義成 double，才能和模擬比對到捨入誤差。
#ifndef LC_REAL
#define LC_REAL float
#endif

namespace labcontrol {
namespace controller {

typedef LC_REAL Real;

extern const uint32_t kId;  // 計算內容的識別碼；模組名稱等註解不影響
extern const uint8_t kInputs;
extern const uint8_t kOutputs;

// 回到時刻 0 的狀態。第一次 step 之前必須呼叫。
void reset();

// 每個取樣時刻呼叫一次：由 u 計算 y，再把狀態更新到下一個取樣時刻。
// 向量與矩陣依序展開，布林以 0 與 1 表示。
void step(const Real *u, Real *y);

}  // namespace controller
}  // namespace labcontrol
