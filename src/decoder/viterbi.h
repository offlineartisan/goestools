#pragma once

extern "C" {
#ifdef HAVE_SSE
#include <correct-sse.h>
#else
#include <correct.h>
#endif
}

#include <array>
#include <util/error.h>

namespace decoder {

class Viterbi {
#ifdef HAVE_SSE
  using conv = correct_convolutional_sse;
#else
  using conv = correct_convolutional;
#endif

public:
  Viterbi() {
    // Initialize Viterbi decoder.
    // Polynomials are not referenced after creation
    // so can be referenced from the stack.
    uint16_t poly[2] = { (uint16_t)0x4f, (uint16_t)0x6d };
#ifdef HAVE_SSE
    v_ = correct_convolutional_sse_create(2, 7, poly);
#else
    v_ = correct_convolutional_create(2, 7, poly);
#endif

    // Precompute 4-bit nibble -> 8 encoded output bits lookup table for
    // rate-1/2 K=7 polynomials {0x4f, 0x6d}, matching libcorrect's
    // bit_writer_write order (poly[0] first, poly[1] second, MSB-first).
    for (unsigned state = 0; state < 64; state++) {
      for (unsigned nib = 0; nib < 16; nib++) {
        unsigned sr = state;
        uint8_t out = 0;
        for (int bit = 3; bit >= 0; bit--) {
          sr = ((sr << 1) | ((nib >> bit) & 1u)) & 0x7fu;
          uint8_t p0 = static_cast<uint8_t>(__builtin_popcount(sr & poly[0]) & 1);
          uint8_t p1 = static_cast<uint8_t>(__builtin_popcount(sr & poly[1]) & 1);
          out = static_cast<uint8_t>((out << 2) | (p0 << 1) | p1);
        }
        encTable_[(state << 4) | nib] = out;
      }
    }
  }

  ~Viterbi() {
#ifdef HAVE_SSE
    correct_convolutional_sse_destroy(v_);
#else
    correct_convolutional_destroy(v_);
#endif
  }

  ssize_t decodeSoft(const uint8_t* encoded, size_t bits, uint8_t* msg) {
#ifdef HAVE_SSE
    return correct_convolutional_sse_decode_soft(v_, encoded, bits, msg);
#else
    return correct_convolutional_decode_soft(v_, encoded, bits, msg);
#endif
  }

  ssize_t encodeLength(size_t len) {
#ifdef HAVE_SSE
    return correct_convolutional_sse_encode_len(v_, len);
#else
    return correct_convolutional_encode_len(v_, len);
#endif
  }

  ssize_t encode(const uint8_t *msg, size_t len, uint8_t *encoded) {
#ifdef HAVE_SSE
    return correct_convolutional_sse_encode(v_, msg, len, encoded);
#else
    return correct_convolutional_encode(v_, msg, len, encoded);
#endif
  }

  ssize_t compareSoft(const uint8_t* original, const uint8_t* msg, size_t bytes) {
    // Rate 1/2, K=7 with 8 flush bits yields 2 * (bytes + 1) encoded bytes,
    // matching encodeLength(bytes) = 2 * (8 * bytes + 8).
    ssize_t errors = 0;
    unsigned state = 0;
    const uint8_t* src = original;

    for (size_t i = 0; i < bytes; i++) {
      uint8_t b = msg[i];
      unsigned hi = b >> 4;
      uint8_t hard0 = encTable_[(state << 4) | hi];
      state = ((state << 4) | hi) & 0x3fu;
      errors += __builtin_popcount(static_cast<unsigned>(packSoftMsbs(src) ^ hard0));
      src += 8;

      unsigned lo = b & 0xfu;
      uint8_t hard1 = encTable_[(state << 4) | lo];
      state = ((state << 4) | lo) & 0x3fu;
      errors += __builtin_popcount(static_cast<unsigned>(packSoftMsbs(src) ^ hard1));
      src += 8;
    }

    // Flush 8 zero bits (order + 1 = 8) matching correct_convolutional_encode.
    uint8_t hard0 = encTable_[state << 4];
    state = (state << 4) & 0x3fu;
    errors += __builtin_popcount(static_cast<unsigned>(packSoftMsbs(src) ^ hard0));
    src += 8;

    uint8_t hard1 = encTable_[state << 4];
    errors += __builtin_popcount(static_cast<unsigned>(packSoftMsbs(src) ^ hard1));

    return errors;
  }

private:
  static inline uint8_t packSoftMsbs(const uint8_t* s) {
    return static_cast<uint8_t>(
        ((s[0] & 0x80u) >> 0) |
        ((s[1] & 0x80u) >> 1) |
        ((s[2] & 0x80u) >> 2) |
        ((s[3] & 0x80u) >> 3) |
        ((s[4] & 0x80u) >> 4) |
        ((s[5] & 0x80u) >> 5) |
        ((s[6] & 0x80u) >> 6) |
        ((s[7] & 0x80u) >> 7));
  }

  conv* v_;

  // 1 KB nibble encoder table for compareSoft (6-bit state x 4-bit nibble).
  std::array<uint8_t, 1024> encTable_;
};

} // namespace decoder
