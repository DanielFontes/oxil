#pragma once

#include <string>

namespace oxil::bridge {

// Shared Metal helpers for Block-H64 TurboQuant 4-bit KV (arXiv:2504.19874, 4.25 bits/dim).
// Exact 16-level N(0,1) Lloyd-Max centroids (MSE = 0.009501, SNR = 20.222 dB) + involutory
// orthonormal 64-dim Walsh-Hadamard transform (H_64) in 5 simd_shuffle_xor steps.
inline const std::string kTq4Header = R"(
using namespace metal;

constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

constant half kTq4CentroidsH[16] = {
    half(-2.7325896f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325896f)
};

inline uint8_t oxil_tq4_quantize(float w) {
  const float a = metal::abs(w);
  const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                 + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                 + uint(a >= 2.4008034f);
  return uint8_t((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

inline float oxil_tq4_sign(uint idx) {
  uint h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

// Orthonormal involutory 64-dim Walsh-Hadamard transform across 32 lanes (2 elems/lane).
inline void oxil_fwht64(thread float& a, thread float& b, uint lane) {
  const float t0 = a + b;
  const float t1 = a - b;
  a = t0;
  b = t1;
  for (ushort s = 1; s <= 16; s <<= 1) {
    const float oa = simd_shuffle_xor(a, s);
    const float ob = simd_shuffle_xor(b, s);
    const bool hi = (lane & s) != 0u;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}
)";

}  // namespace oxil::bridge
