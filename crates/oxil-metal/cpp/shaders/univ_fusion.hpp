#pragma once
#include "qgemm_m3.hpp"
#include "qgemm_m4_nax.hpp"

namespace oxil::metal {
// Appended to the Q4/Q6/Q8 shader library. Each projection keeps its own
// mmap-backed weights, scales and biases. No packed copy of the model.
inline constexpr const char* kUnivFusion = R"(
#if OXIL_FUSION_NAX
using FusionT = bfloat;
#else
using FusionT = OxilMmaT;
#endif
kernel void univ_fused_affine(
    device FusionT* x [[buffer(0)]], const device float* scale [[buffer(1)]],
    constant QgemmParams* params [[buffer(2)]],
    const device uchar* w0 [[buffer(3)]], const device ushort* s0 [[buffer(4)]],
    const device ushort* b0 [[buffer(5)]], device ushort* y0 [[buffer(6)]],
    const device uchar* w1 [[buffer(7)]], const device ushort* s1 [[buffer(8)]],
    const device ushort* b1 [[buffer(9)]], device ushort* y1 [[buffer(10)]],
    const device uchar* w2 [[buffer(11)]], const device ushort* s2 [[buffer(12)]],
    const device ushort* b2 [[buffer(13)]], device ushort* y2 [[buffer(14)]],
    const device uchar* w3 [[buffer(15)]], const device ushort* s3 [[buffer(16)]],
    const device ushort* b3 [[buffer(17)]], device ushort* y3 [[buffer(18)]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint slot = 0u;
#if OXIL_FUSION_GLU
  // Two 32-column halves of the same tile, paired before the BF16 store.
  slot = tid / 64u;
#else
  while (slot < 3u && tile.y >= params[slot].N / 64u) {
    tile.y -= params[slot].N / 64u;
    ++slot;
  }
#endif
  const device uchar* w = slot == 0 ? w0 : slot == 1 ? w1 : slot == 2 ? w2 : w3;
  const device ushort* s = slot == 0 ? s0 : slot == 1 ? s1 : slot == 2 ? s2 : s3;
  const device ushort* b = slot == 0 ? b0 : slot == 1 ? b1 : slot == 2 ? b2 : b3;
  device ushort* y = slot == 0 ? y0 : slot == 1 ? y1 : slot == 2 ? y2 : y3;
  constant QgemmParams& p = params[OXIL_FUSION_GLU ? 0u : slot];
#if OXIL_FUSION_NAX
  alignas(16) threadgroup bfloat wb0[64 * 72], wb1[64 * 72];
  qgemm_q468_nax_impl<bfloat, OXIL_FUSION_BITS, OXIL_FUSION_TM, OXIL_FUSION_GLU>(
      x, w, s, b, y, p, tile, tid, wb0, wb1);
#else
  alignas(16) threadgroup OxilMmaT xs[2 * 64 * (OXIL_FUSION_TM + 4)], ws[4 * 16 * 72];
  oxil_yt_tile<OXIL_FUSION_GLU, OXIL_FUSION_TM == 16>(x, scale, w, s, b, y, p, tile, sg, lane, xs, ws);
#endif
}
)";

inline std::string build_univ_fusion_source(bool nax, bool bf, bool glu, unsigned tm,
                                            unsigned gs, unsigned bits) {
  std::string src = nax ? kQgemmM4NaxSource : build_qgemm_m3_source(bf, int(bits), int(gs));
  src += "\n#define OXIL_FUSION_NAX " + std::to_string(nax) +
         "\n#define OXIL_FUSION_BITS " + std::to_string(bits) +
         "\n#define OXIL_FUSION_GLU " + std::to_string(glu) +
         "\n#define OXIL_FUSION_TM " + std::to_string(tm) + "\n";
  return src + kUnivFusion;
}
}  // namespace oxil::metal
