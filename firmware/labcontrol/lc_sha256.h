// SHA-256（FIPS 180-4）與 HMAC（RFC 2104），供身分驗證使用。
//
// 不使用晶片的函式庫，因為它的介面隨版本改變，而且在電腦上無法測試同一份程式。
// 執行的步驟只和長度有關，和內容無關。
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace labcontrol {

const uint8_t DIGEST_SIZE = 32;

class Sha256 {
 public:
  Sha256();
  void add(const uint8_t *data, size_t size);
  void finish(uint8_t *digest);  // 之後不可再使用

 private:
  void block();

  uint32_t state_[8];
  uint8_t data_[64];
  uint8_t used_ = 0;
  uint64_t total_ = 0;
};

class Hmac {
 public:
  Hmac(const uint8_t *key, uint8_t size);  // 金鑰最長 64 個位元組
  void add(const void *data, size_t size) { inner_.add(static_cast<const uint8_t *>(data), size); }
  void finish(uint8_t *digest);

 private:
  Sha256 inner_;
  Sha256 outer_;
};

}  // namespace labcontrol
