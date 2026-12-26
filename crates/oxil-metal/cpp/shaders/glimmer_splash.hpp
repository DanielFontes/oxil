#pragma once

namespace oxil::metal {
// A signed orthonormal H32 is applied to both operands along K. Each SIMD
// group owns one block, so the transform needs no intermediate global writes.
constexpr const char* splash_source = R"(
#include <metal_stdlib>
using namespace metal;
inline float bf(ushort u) { return as_type<float>(uint(u) << 16); }
inline bool bad(float f) { return (as_type<uint>(f) & 0x7f800000u) == 0x7f800000u; }
inline float rotate32(float v, uint lane) {
  v *= ((0xa76c319du >> lane) & 1u) ? -1.f : 1.f;
  for (ushort d = 1; d <= 16; d <<= 1) {
    float peer = simd_shuffle_xor(v, d);
    v = peer + ((lane & d) ? -v : v);
  }
  return v * 0.1767766952966369f;
}

// mode 0: affine weight row; 1: normalized BF16 input; 2: gate/up
// results. Store scales in units of 16 since MIL dequantizes by 1/16.
struct Pack { uint mode, width, stride, start, bits, f16, offset, gelu; };
kernel void splash_pack(device const uchar* src, device const ushort* scales,
                        device const ushort* bias, device char* dst, device float* unit,
                        device const float* sx, device const float* sw,
                        device atomic_uint* fault, constant Pack& p,
                        uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[8];
  float values[26]; // 6656 / 256, all supported widths are multiples of 256
  float peak = 0.f;
  for (uint c = t; c < p.width; c += 256) {
    uint j = p.start + r * p.stride + c;
    float v;
    if (!p.mode) {
      uint bit = j * p.bits, b = bit >> 3, shift = bit & 7;
      uint q = src[b];
      if (shift + p.bits > 8) q |= uint(src[b+1]) << 8;
      q = (q >> shift) & ((1u << p.bits) - 1u);
      ushort s = scales[j >> 6], z = bias[j >> 6];
      v = float(q) * (p.f16 ? float(as_type<half>(s)) : bf(s)) +
          (p.f16 ? float(as_type<half>(z)) : bf(z));
    } else if (p.mode == 1) {
      v = bf(reinterpret_cast<device const ushort*>(src)[j]);
    } else {
      device const half* gu = reinterpret_cast<device const half*>(src);
      float g = float(gu[j]) * sx[r] * sw[c];
      float u = float(gu[j+p.width]) * sx[r] * sw[c+p.width];
      float a = p.gelu ? 0.5f * g * (1.f + precise::tanh(0.79788456f * (g + 0.044715f*g*g*g)))
                       : g / (1.f + exp(-g));
      v = a * u;
      if ((as_type<ushort>(gu[j]) & 0x7c00u) == 0x7c00u ||
          (as_type<ushort>(gu[j+p.width]) & 0x7c00u) == 0x7c00u)
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
    float z = rotate32(v, lane);
    if (bad(z)) {
      atomic_store_explicit(fault, 1u, memory_order_relaxed);
      z = 0.f;
    }
    values[c >> 8] = z;
    peak = max(peak, abs(z));
  }
  peak = simd_max(peak);
  if (!lane) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = max(simd_max(lane < 8 ? peaks[lane] : 0.f), 1e-12f);
  if (!t) unit[p.offset + r] = peak * (16.f/127.f);
  for (uint c = t; c < p.width; c += 256)
    dst[(p.offset + r)*p.width + c] = char(clamp(rint(values[c >> 8] * (127.f/peak)), -127.f, 127.f));
}

// Compact the leading columns of the packed down projection without
// changing the Q4/Q6/Q8 kernels or materializing a dense GPU matrix.
kernel void splash_copy(device const uint4* src, device uint4* dst, constant uint2& pitch,
                        uint i [[thread_position_in_grid]]) {
  dst[i] = src[(i/pitch.y)*pitch.x + i%pitch.y];
}
kernel void splash_join(device const half* partial, device const float* sx, device const float* sw,
                        device ushort* out, device atomic_uint* fault, uint i [[thread_position_in_grid]]) {
  float y = bf(out[i]) + float(partial[i])*sx[i/6656]*sw[i%6656];
  uint u = as_type<uint>(y);
  ushort result = ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  if ((as_type<ushort>(partial[i]) & 0x7c00u) == 0x7c00u || (result & 0x7f80u) == 0x7f80u)
    atomic_store_explicit(fault, 1u, memory_order_relaxed);
  out[i] = result;
}
// One SIMD reduction per 32 columns of a 512-row calibration tile. Keep
// invalidity explicit: fast-math must not erase a NaN/Inf comparison.
kernel void splash_measure(device const ushort* full, device const ushort* part,
                           device const ushort* split, device float4* sums,
                           uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  float4 v = 0.f;
  for (uint c = t; c < 6656; c += 256) {
    uint i = row*6656 + c;
    float g = bf(full[i]), p = bf(part[i]), s = bf(split[i]);
    v += float4((s-g)*(s-g), (g-p)*(g-p), g*g, float(bad(g) || bad(p) || bad(s)));
  }
  v = simd_sum(v);
  if (!lane) sums[row*8 + sg] = v;
}
)";
} // namespace oxil::metal
