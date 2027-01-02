#include "lc_sha256.h"

#include "firmware.h"

#if LC_IDENTITY

namespace labcontrol {

namespace {

const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotate(uint32_t value, uint8_t bits) {
  return value >> bits | value << (32 - bits);
}

}  // namespace

Sha256::Sha256()
    : state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
             0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19} {}

void Sha256::add(const uint8_t *data, size_t size) {
  total_ += size;
  while (size--) {
    data_[used_++] = *data++;
    if (used_ == sizeof data_) block();
  }
}

void Sha256::finish(uint8_t *digest) {
  const uint64_t bits = total_ * 8;
  const uint8_t one = 0x80, zero = 0;
  add(&one, 1);
  while (used_ != 56) add(&zero, 1);
  for (uint8_t i = 0; i < 8; i++) data_[56 + i] = bits >> (56 - 8 * i);
  block();
  for (uint8_t i = 0; i < DIGEST_SIZE; i++) digest[i] = state_[i / 4] >> (24 - 8 * (i % 4));
}

void Sha256::block() {
  uint32_t w[64];
  for (uint8_t i = 0; i < 16; i++)
    w[i] = uint32_t(data_[4 * i]) << 24 | uint32_t(data_[4 * i + 1]) << 16 |
           uint32_t(data_[4 * i + 2]) << 8 | data_[4 * i + 3];
  for (uint8_t i = 16; i < 64; i++) {
    const uint32_t a = w[i - 15], b = w[i - 2];
    w[i] = w[i - 16] + (rotate(a, 7) ^ rotate(a, 18) ^ a >> 3) + w[i - 7] +
           (rotate(b, 17) ^ rotate(b, 19) ^ b >> 10);
  }
  uint32_t s[8];
  for (uint8_t i = 0; i < 8; i++) s[i] = state_[i];
  for (uint8_t i = 0; i < 64; i++) {
    const uint32_t one = s[7] + (rotate(s[4], 6) ^ rotate(s[4], 11) ^ rotate(s[4], 25)) +
                         ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i];
    const uint32_t two = (rotate(s[0], 2) ^ rotate(s[0], 13) ^ rotate(s[0], 22)) +
                         ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
    for (uint8_t j = 7; j; j--) s[j] = s[j - 1];
    s[4] += one;
    s[0] = one + two;
  }
  for (uint8_t i = 0; i < 8; i++) state_[i] += s[i];
  used_ = 0;
}

Hmac::Hmac(const uint8_t *key, uint8_t size) {
  for (uint8_t i = 0; i < 64; i++) {
    const uint8_t byte = i < size ? key[i] : 0;
    const uint8_t in = byte ^ 0x36, out = byte ^ 0x5C;
    inner_.add(&in, 1);
    outer_.add(&out, 1);
  }
}

void Hmac::finish(uint8_t *digest) {
  inner_.finish(digest);
  outer_.add(digest, DIGEST_SIZE);
  outer_.finish(digest);
}

}  // namespace labcontrol

#endif
