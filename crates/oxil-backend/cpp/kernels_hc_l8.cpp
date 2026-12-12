#include "kernels.hpp"
#include "kernels_pillar_c.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Zero-spill Metal helpers for 3-launch Weight-Outer HC decode/verify (L = 3..=8).
const std::string kHcL8Header = R"(
using namespace metal;

inline float4 oxil_u8_f4(uint32_t w) {
  const uchar4 u = as_type<uchar4>(w);
  return float4(float(u.x), float(u.y), float(u.z), float(u.w));
}
inline float4 oxil_u4_lo_f4(uint32_t w) {
  return float4(float(w & 0xfu), float((w >> 4) & 0xfu),
                float((w >> 8) & 0xfu), float((w >> 12) & 0xfu));
}
inline float4 oxil_u4_hi_f4(uint32_t w) {
  return float4(float((w >> 16) & 0xfu), float((w >> 20) & 0xfu),
                float((w >> 24) & 0xfu), float((w >> 28) & 0xfu));
}
template <typename T>
inline float4 oxil_dev_f4(const device T* p) {
  const vec<T, 4> v = ((const device vec<T, 4>*)p)[0];
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
template <typename T>
inline float4 oxil_tg_f4(const threadgroup T* p) {
  const vec<T, 4> v = ((const threadgroup vec<T, 4>*)p)[0];
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
template <typename T, int K, int SEQ_L>
inline void oxil_hc_acc4(
    float4 w0, const device T* xk,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& a4, thread float& a5, thread float& a6, thread float& a7) {
  if constexpr (SEQ_L > 0) a0 += dot(w0, oxil_dev_f4(xk));
  if constexpr (SEQ_L > 1) a1 += dot(w0, oxil_dev_f4(xk + size_t(K)));
  if constexpr (SEQ_L > 2) a2 += dot(w0, oxil_dev_f4(xk + 2u * size_t(K)));
  if constexpr (SEQ_L > 3) a3 += dot(w0, oxil_dev_f4(xk + 3u * size_t(K)));
  if constexpr (SEQ_L > 4) a4 += dot(w0, oxil_dev_f4(xk + 4u * size_t(K)));
  if constexpr (SEQ_L > 5) a5 += dot(w0, oxil_dev_f4(xk + 5u * size_t(K)));
  if constexpr (SEQ_L > 6) a6 += dot(w0, oxil_dev_f4(xk + 6u * size_t(K)));
  if constexpr (SEQ_L > 7) a7 += dot(w0, oxil_dev_f4(xk + 7u * size_t(K)));
}
template <typename T, int R, int HAS_INJ>
inline void oxil_hc_store_act(
    float raw, int tok, uint row, float inv_hc, device T* acts, device T* inj) {
  const float v = float(T(raw * inv_hc));
  const float sig = float(T(1.0f / (1.0f + metal::exp(-v))));
  if (row < uint(R)) {
    acts[size_t(tok) * size_t(R) + size_t(row)] = T(v * sig);
  } else if constexpr (HAS_INJ == 1) {
    inj[size_t(tok) * 4u + size_t(row - uint(R))] = T(2.0f * sig);
  }
}
template <typename T>
inline float oxil_hc_up_tok(
    float4 w0, float4 w1, float4 w2, float4 w3,
    const threadgroup T* ap, const device T* xn_tok, size_t nj, uint hl) {
  float d = dot(w0, oxil_tg_f4(ap)) + dot(w1, oxil_tg_f4(ap + 4))
          + dot(w2, oxil_tg_f4(ap + 8)) + dot(w3, oxil_tg_f4(ap + 12));
  d += simd_shuffle_down(d, 8);
  d += simd_shuffle_down(d, 4);
  d += simd_shuffle_down(d, 2);
  d += simd_shuffle_down(d, 1);
  if (hl == 0u) {
    const float gate = float(T(1.0f / (1.0f + metal::exp(-d))));
    return float(T(gate * float(xn_tok[nj])));
  }
  return 0.0f;
}
)";

// Launch 2 (65 TGs x 4 SGs = 260 rows, 0 SRAM, 0 barriers): Reads down_w ONCE for all L tokens,
// streams L2-resident xn [L, 8192] (~131 KB), ~26 regs/thread (zero spill), fuses SiLU & 2*sigmoid.
const std::string kHcDownL8Src = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.y * 4u + sg;
  constexpr int PR = HAS_INJ ? (R + 4) : R;
  if (row >= uint(PR)) return;

  constexpr uint SCALE_SHIFT = (GS_D == 128) ? 3u : ((GS_D == 64) ? 2u : 1u);
  size_t idx16 = size_t(row) * size_t(K / 16) + size_t(lane);
  size_t g_idx = size_t(row) * size_t(K / GS_D) + size_t(lane >> SCALE_SHIFT);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (int k = 0; k < K; k += 512) {
    const float sc = float(down_s[g_idx]), bi = float(down_b[g_idx]);
    const device T* xk = xn + size_t(k) + size_t(lane) * 16u;
    if constexpr (BITS_D == 4) {
      const uint2 wv = ((const device uint2*)down_w)[idx16];
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u4_lo_f4(wv.x) * sc + bi, xk, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u4_hi_f4(wv.x) * sc + bi, xk + 4, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u4_lo_f4(wv.y) * sc + bi, xk + 8, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u4_hi_f4(wv.y) * sc + bi, xk + 12, a0, a1, a2, a3, a4, a5, a6, a7);
    } else {
      const uint4 wv = ((const device uint4*)down_w)[idx16];
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u8_f4(wv.x) * sc + bi, xk, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u8_f4(wv.y) * sc + bi, xk + 4, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u8_f4(wv.z) * sc + bi, xk + 8, a0, a1, a2, a3, a4, a5, a6, a7);
      oxil_hc_acc4<T, K, SEQ_L>(oxil_u8_f4(wv.w) * sc + bi, xk + 12, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    idx16 += 32u;
    g_idx += size_t(512 / GS_D);
  }
  if constexpr (SEQ_L > 0) a0 = simd_sum(a0);
  if constexpr (SEQ_L > 1) a1 = simd_sum(a1);
  if constexpr (SEQ_L > 2) a2 = simd_sum(a2);
  if constexpr (SEQ_L > 3) a3 = simd_sum(a3);
  if constexpr (SEQ_L > 4) a4 = simd_sum(a4);
  if constexpr (SEQ_L > 5) a5 = simd_sum(a5);
  if constexpr (SEQ_L > 6) a6 = simd_sum(a6);
  if constexpr (SEQ_L > 7) a7 = simd_sum(a7);
  if (lane == 0u) {
    const float inv_hc = float(T(0.25f));
    if constexpr (SEQ_L > 0) oxil_hc_store_act<T, R, HAS_INJ>(a0, 0, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 1) oxil_hc_store_act<T, R, HAS_INJ>(a1, 1, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 2) oxil_hc_store_act<T, R, HAS_INJ>(a2, 2, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 3) oxil_hc_store_act<T, R, HAS_INJ>(a3, 3, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 4) oxil_hc_store_act<T, R, HAS_INJ>(a4, 4, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 5) oxil_hc_store_act<T, R, HAS_INJ>(a5, 5, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 6) oxil_hc_store_act<T, R, HAS_INJ>(a6, 6, row, inv_hc, acts, inj);
    if constexpr (SEQ_L > 7) oxil_hc_store_act<T, R, HAS_INJ>(a7, 7, row, inv_hc, acts, inj);
  }
)";

// Launch 3 (512 TGs x 2 SGs = 4 half-SIMDs/TG, 4 KB SRAM): Reads up_w ONCE for all L tokens,
// vectorized vec<T,4> SRAM loads, fuses sigmoid * xn + stream mean.
const std::string kHcUpMixL8Src = R"(
  constexpr int HC = 4, R = 256;
  constexpr size_t ROW_U16B = size_t(R / 16), ROW_GROUPS = size_t(R / GS_U);
  constexpr uint SCALE_SHIFT = (GS_U == 128) ? 3u : ((GS_U == 64) ? 2u : 1u);

  threadgroup T tg_acts[SEQ_L * R];
  const uint gy = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint t = sg * 32u + lane;
  for (uint i = t; i < uint(SEQ_L * (R / 4)); i += 64u) {
    ((threadgroup vec<T, 4>*)tg_acts)[i] = ((const device vec<T, 4>*)acts)[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_id = lane >> 4;
  const uint hl = lane & 15u;
  const uint h_idx = gy * 4u + sg * 2u + half_id;
  const size_t gq = size_t(hl >> SCALE_SHIFT);
  const size_t k_stride = size_t(HC * H);

  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
  float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
  for (int s = 0; s < HC; ++s) {
    const size_t nj = size_t(s) * size_t(H) + size_t(h_idx);
    const float sc = float(up_s[nj * ROW_GROUPS + gq]);
    const float bi = float(up_b[nj * ROW_GROUPS + gq]);
    float4 w0, w1, w2, w3;
    if constexpr (BITS_U == 4) {
      const uint2 wv = ((const device uint2*)up_w)[nj * ROW_U16B + size_t(hl)];
      w0 = oxil_u4_lo_f4(wv.x) * sc + bi; w1 = oxil_u4_hi_f4(wv.x) * sc + bi;
      w2 = oxil_u4_lo_f4(wv.y) * sc + bi; w3 = oxil_u4_hi_f4(wv.y) * sc + bi;
    } else {
      const uint4 wv = ((const device uint4*)up_w)[nj * ROW_U16B + size_t(hl)];
      w0 = oxil_u8_f4(wv.x) * sc + bi; w1 = oxil_u8_f4(wv.y) * sc + bi;
      w2 = oxil_u8_f4(wv.z) * sc + bi; w3 = oxil_u8_f4(wv.w) * sc + bi;
    }
    const threadgroup T* a_hl = tg_acts + size_t(hl) * 16u;
    if constexpr (SEQ_L > 0) m0 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl, xn, nj, hl);
    if constexpr (SEQ_L > 1) m1 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + R, xn + k_stride, nj, hl);
    if constexpr (SEQ_L > 2) m2 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 2 * R, xn + 2u * k_stride, nj, hl);
    if constexpr (SEQ_L > 3) m3 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 3 * R, xn + 3u * k_stride, nj, hl);
    if constexpr (SEQ_L > 4) m4 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 4 * R, xn + 4u * k_stride, nj, hl);
    if constexpr (SEQ_L > 5) m5 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 5 * R, xn + 5u * k_stride, nj, hl);
    if constexpr (SEQ_L > 6) m6 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 6 * R, xn + 6u * k_stride, nj, hl);
    if constexpr (SEQ_L > 7) m7 += oxil_hc_up_tok<T>(w0, w1, w2, w3, a_hl + 7 * R, xn + 7u * k_stride, nj, hl);
  }
  if (hl == 0u) {
    if constexpr (SEQ_L > 0) mixed[size_t(h_idx)] = T(m0 * 0.25f);
    if constexpr (SEQ_L > 1) mixed[size_t(H) + size_t(h_idx)] = T(m1 * 0.25f);
    if constexpr (SEQ_L > 2) mixed[2u * size_t(H) + size_t(h_idx)] = T(m2 * 0.25f);
    if constexpr (SEQ_L > 3) mixed[3u * size_t(H) + size_t(h_idx)] = T(m3 * 0.25f);
    if constexpr (SEQ_L > 4) mixed[4u * size_t(H) + size_t(h_idx)] = T(m4 * 0.25f);
    if constexpr (SEQ_L > 5) mixed[5u * size_t(H) + size_t(h_idx)] = T(m5 * 0.25f);
    if constexpr (SEQ_L > 6) mixed[6u * size_t(H) + size_t(h_idx)] = T(m6 * 0.25f);
    if constexpr (SEQ_L > 7) mixed[7u * size_t(H) + size_t(h_idx)] = T(m7 * 0.25f);
  }
)";

}  // namespace

std::unique_ptr<HcDecodeOut> op_hc_decode_fused_l8(
    const MlxArray& hyper_in, const MlxArray& prev_branch, const MlxArray& prev_inj,
    bool has_write, bool emit_updated_hyper, const MlxArray& hc_norm,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& up_w, const MlxArray& up_s, const MlxArray& up_b,
    std::int32_t hidden_size, std::int32_t lowrank_dim, bool has_inject, float eps,
    rust::Slice<const std::int32_t> qspec) {
  static const auto k_down = mx::fast::metal_kernel(
      "oxil_hc_down_l8", {"xn", "down_w", "down_s", "down_b"}, {"acts", "inj"},
      kHcDownL8Src, kHcL8Header);
  static const auto k_up = mx::fast::metal_kernel(
      "oxil_hc_up_mix_l8_vec", {"acts", "xn", "up_w", "up_s", "up_b"}, {"mixed"},
      kHcUpMixL8Src, kHcL8Header);

  const int bits_d = int(qspec[0]), gs_d = int(qspec[1]);
  const int bits_u = int(qspec[2]), gs_u = int(qspec[3]);
  mx::Dtype dt = hyper_in.inner.dtype();
  int seq_len = hyper_in.inner.shape(1);
  int h = int(hidden_size), r = int(lowrank_dim), k = 4 * h;
  int pr = has_inject ? (r + 4) : r;
  bool emit_y = has_write && emit_updated_hyper;

  std::unique_ptr<MlxArray> updated_arr;
  std::unique_ptr<MlxArray> xn_arr;
  if (has_write) {
    auto pair = op_hc_inject_and_norm(hyper_in, prev_branch, prev_inj, hc_norm, eps);
    updated_arr = std::move(pair->first);
    xn_arr = std::move(pair->second);
  } else {
    xn_arr = op_zero_centered_rms_norm_metal(hyper_in, hc_norm, hidden_size, eps);
    updated_arr = std::make_unique<MlxArray>(hyper_in.inner);
  }

  int pr_grid = ((pr + 3) / 4) * 4;
  int inj_len = has_inject ? 4 : 1;
  auto l2 = k_down(
      {xn_arr->inner, down_w.inner, down_s.inner, down_b.inner},
      {mx::Shape{seq_len, r}, mx::Shape{1, seq_len, inj_len}},
      {dt, dt}, {32, pr_grid, 1}, {32, 4, 1},
      {{"T", dt}, {"K", k}, {"R", r}, {"BITS_D", bits_d}, {"GS_D", gs_d},
       {"HAS_INJ", has_inject ? 1 : 0}, {"SEQ_L", seq_len}},
      std::nullopt, false, {});

  auto l3 = k_up(
      {l2.at(0), xn_arr->inner, up_w.inner, up_s.inner, up_b.inner},
      {mx::Shape{1, seq_len, h}},
      {dt}, {32, (h / 4) * 2, 1}, {32, 2, 1},
      {{"T", dt}, {"H", h}, {"BITS_U", bits_u}, {"GS_U", gs_u}, {"SEQ_L", seq_len}},
      std::nullopt, false, {});

  auto out = std::make_unique<HcDecodeOut>();
  out->mixed_input = std::make_unique<MlxArray>(std::move(l3.at(0)));
  out->injection_weights = std::make_unique<MlxArray>(std::move(l2.at(1)));
  out->updated_hyper = emit_y ? std::move(updated_arr) : std::make_unique<MlxArray>(hyper_in.inner);
  return out;
}

}  // namespace oxil::bridge
