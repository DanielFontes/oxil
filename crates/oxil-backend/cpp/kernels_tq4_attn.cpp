#include "kernels_pillar_c.hpp"
#include "kernels_tq4_common.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Pass 1 (or single-pass when SPLITS == 1): Fused Hadamard-domain GQA-shared TQ4 attention.
// Transforms Q ONCE via H_64, then computes K dot products & V accumulation directly on 4-bit
// nibble codes using threadgroup float cb[16] with ZERO inverse FWHT in the inner loop!
// Runtime params = [l_q, k_cap, k_sel, past_len].
const std::string kTq4AttnP1Src = R"(
  constexpr int GQA = 8;
  constexpr int NB = D / 64;
  constexpr int C_TOK = D / 2;
  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const int trunk_len = params[4];
  const int fork_idx = params[5];
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = q_sp / uint(SPLITS);
  const bool is_alt_q = (trunk_len < int(l_q)) && (int(q_idx) >= trunk_len);
  const uint sp = q_sp % uint(SPLITS);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * uint(GQA) + sg;

  alignas(16) threadgroup uint8_t kc[COMPRESS * C_TOK];
  alignas(16) threadgroup uint8_t vc[COMPRESS * C_TOK];
  threadgroup half ks[COMPRESS * NB];
  threadgroup half vs[COMPRESS * NB];

  // Load query and apply Rademacher signs + orthonormal H_64 ONCE per query.
  const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
  float qa[NB];
  float qb[NB];
  float acca[NB];
  float accb[NB];
  for (int b = 0; b < NB; ++b) {
    const uint g0 = uint(b) * 64u + lane * 2u;
    qa[b] = float(qp[g0]) * oxil_tq4_sign(g0);
    qb[b] = float(qp[g0 + 1u]) * oxil_tq4_sign(g0 + 1u);
    oxil_fwht64(qa[b], qb[b], lane);
    acca[b] = 0.0f;
    accb[b] = 0.0f;
  }
  float m = -INFINITY;
  float l = 0.0f;

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  const int q_end = past_len + int(q_idx) + 1;
  const bool has_fork = (trunk_len < int(l_q));
  const int complete_blks = (HAS_SPARSE == 1 && has_fork) ? (past_len / COMPRESS) : (q_end / COMPRESS);
  const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / SPLITS;
  const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;

  // Cooperative vectorized uint32 load: (COMPRESS*C_TOK)/4 u32s per block (128 u32s for D=256,C=4).
  constexpr uint U32_PER_BLK = uint(COMPRESS * C_TOK) / 4u;
  constexpr uint U32_PER_TOK = uint(C_TOK) / 4u;

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi;
    if (blk < 0 || (has_fork && blk >= complete_blks)) continue;
    for (uint u = tid; u < U32_PER_BLK; u += 256u) {
      const size_t idx_u32 = size_t(blk) * size_t(U32_PER_BLK) + size_t(u);
      ((threadgroup uint32_t*)kc)[u] = ((const device uint32_t*)kc_head)[idx_u32];
      ((threadgroup uint32_t*)vc)[u] = ((const device uint32_t*)vc_head)[idx_u32];
    }
    if (tid < uint(COMPRESS * NB)) {
      const size_t st = size_t(blk) * size_t(COMPRESS) + size_t(tid / uint(NB));
      const size_t sb = size_t(tid % uint(NB));
      ks[tid] = ks_head[st * size_t(NB) + sb];
      vs[tid] = vs_head[st * size_t(NB) + sb];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < COMPRESS; ++t) {
      const int tpos = blk * COMPRESS + t;
      if (is_alt_q && tpos > past_len + fork_idx && tpos < past_len + trunk_len) continue;
      float dot = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
        dot += (qa[b] * kTq4Centroids[bk & 0x0Fu] + qb[b] * kTq4Centroids[bk >> 4]) * sk;
      }
      dot = simd_sum(dot) * scale;
      const float new_m = metal::max(m, dot);
      const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - new_m);
      const float p = metal::fast::exp(dot - new_m);
      l = l * alpha + p;
      m = new_m;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
        acca[b] = acca[b] * alpha + ps * kTq4Centroids[bv & 0x0Fu];
        accb[b] = accb[b] * alpha + ps * kTq4Centroids[bv >> 4];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(sp) == SPLITS - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    for (int t_off = 0; t_off < tail_len; t_off += COMPRESS) {
      const int chunk = metal::min(COMPRESS, tail_len - t_off);
      const int c_start = tail_start + t_off;
      const uint tail_u32 = uint(chunk) * U32_PER_TOK;
      for (uint u = tid; u < tail_u32; u += 256u) {
        const size_t pos_u32 = size_t(c_start) * size_t(U32_PER_TOK) + size_t(u);
        ((threadgroup uint32_t*)kc)[u] = ((const device uint32_t*)kc_head)[pos_u32];
        ((threadgroup uint32_t*)vc)[u] = ((const device uint32_t*)vc_head)[pos_u32];
      }
      if (tid < uint(chunk * NB)) {
        const size_t st = size_t(c_start) + size_t(tid / uint(NB));
        const size_t sb = size_t(tid % uint(NB));
        ks[tid] = ks_head[st * size_t(NB) + sb];
        vs[tid] = vs_head[st * size_t(NB) + sb];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = 0; t < chunk; ++t) {
        const int tpos = c_start + t;
        if (is_alt_q && tpos > past_len + fork_idx && tpos < past_len + trunk_len) continue;
        float dot = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot += (qa[b] * kTq4Centroids[bk & 0x0Fu] + qb[b] * kTq4Centroids[bk >> 4]) * sk;
        }
        dot = simd_sum(dot) * scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - new_m);
        const float p = metal::fast::exp(dot - new_m);
        l = l * alpha + p;
        m = new_m;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
          acca[b] = acca[b] * alpha + ps * kTq4Centroids[bv & 0x0Fu];
          accb[b] = accb[b] * alpha + ps * kTq4Centroids[bv >> 4];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (SPLITS == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    for (int b = 0; b < NB; ++b) {
      float a = acca[b] * inv_l;
      float bv = accb[b] * inv_l;
      oxil_fwht64(a, bv, lane);
      const uint g0 = uint(b) * 64u + lane * 2u;
      op[g0] = T(a * oxil_tq4_sign(g0));
      op[g0 + 1u] = T(bv * oxil_tq4_sign(g0 + 1u));
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
    device float* po = part_o + slot * size_t(D);
    for (int b = 0; b < NB; ++b) {
      const uint g0 = uint(b) * 64u + lane * 2u;
      po[g0] = acca[b];
      po[g0 + 1u] = accb[b];
    }
    if (lane == 0) {
      part_m[slot] = m;
      part_l[slot] = l;
    }
  }
)";

// Pass 2: Combines splits in the Hadamard domain and applies ONE inverse H_64 + Rademacher signs.
// 1 TG per (q_h, q_idx) with NB=4 simdgroups (1 simdgroup per 64-dim block).
const std::string kTq4AttnP2Src = R"(
  const uint q_h = threadgroup_position_in_grid.y;
  const uint q_idx = threadgroup_position_in_grid.z;
  const uint b = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(l_q_in);
  const size_t base = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS);
  const uint g0 = b * 64u + lane * 2u;

  float g_max = -INFINITY;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float mv = part_m[base + size_t(sp)];
    if (mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float ga = 0.0f;
  float gb = 0.0f;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const size_t off = (base + size_t(sp)) * size_t(D) + size_t(g0);
    ga += w * part_o[off];
    gb += w * part_o[off + 1u];
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  ga *= inv_l;
  gb *= inv_l;
  oxil_fwht64(ga, gb, lane);
  device T* op = out + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
  op[g0] = T(ga * oxil_tq4_sign(g0));
  op[g0 + 1u] = T(gb * oxil_tq4_sign(g0 + 1u));
)";

}  // namespace

std::unique_ptr<MlxArray> op_qsa_tq4_attention_tree(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale,
    std::int32_t trunk_len,
    std::int32_t fork_idx) {
  static const auto k_p1 = mx::fast::metal_kernel(
      "oxil_tq4_attn_p1",
      {"q", "k_codes", "k_scales", "v_codes", "v_scales", "top_blocks", "params", "scale"},
      {"out_direct", "part_o", "part_m", "part_l"},
      kTq4AttnP1Src,
      kTq4Header);
  static const auto k_p2 = mx::fast::metal_kernel(
      "oxil_tq4_attn_p2",
      {"part_o", "part_m", "part_l", "l_q_in"},
      {"out"},
      kTq4AttnP2Src,
      kTq4Header);

  mx::Dtype dt = queries.inner.dtype();
  int h_q = queries.inner.shape(1);
  int l_q = queries.inner.shape(2);
  int d = queries.inner.shape(3);
  int h_kv = k_codes_buf.inner.shape(1);
  int k_cap = k_codes_buf.inner.shape(2);
  int k_sel = has_sparse ? top_blocks.inner.shape(1) : 1;
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (tl < 1 || tl > l_q || fi < 0 || fi >= tl) {
    throw std::invalid_argument("op_qsa_tq4_attention_tree invalid tree parameters");
  }
  const int n_blks_est = has_sparse ? k_sel : ((past_len + l_q) / 4);
  if (dt != mx::float32 && d == 256 && compress_ratio == 4 && h_q == h_kv * 8 &&
      (tl == l_q || l_q <= 8) && (l_q >= 9 || n_blks_est >= 64)) {
    return op_qsa_tq4_attention_mma_tree(
        queries, k_codes_buf, k_scales_buf, v_codes_buf, v_scales_buf, top_blocks, has_sparse,
        past_len, scale, trunk_len, fork_idx);
  }
  int splits = (l_q <= 4) ? 32 : ((l_q <= 8) ? 8 : 1);

  std::int32_t p1_vals[6] = {l_q, k_cap, k_sel, past_len, trunk_len, fork_idx};
  mx::array p1_params(p1_vals, mx::Shape{6}, mx::int32);
  mx::array scale_arr(scale, mx::float32);

  mx::Shape direct_shape = (splits == 1) ? mx::Shape{1, h_q, l_q, d} : mx::Shape{1};
  mx::Shape po_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits, d} : mx::Shape{1};
  mx::Shape pm_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits} : mx::Shape{1};

  mx::array tb_arg = has_sparse ? top_blocks.inner : mx::zeros(mx::Shape{1}, mx::int32);
  auto p1 = k_p1(
      {queries.inner, k_codes_buf.inner, k_scales_buf.inner, v_codes_buf.inner,
       v_scales_buf.inner, tb_arg, p1_params, scale_arr},
      {direct_shape, po_shape, pm_shape, pm_shape},
      {dt, mx::float32, mx::float32, mx::float32},
      {32, 8 * h_kv, l_q * splits},
      {32, 8, 1},
      {{"T", dt}, {"D", d}, {"SPLITS", splits}, {"COMPRESS", static_cast<int>(compress_ratio)},
       {"HAS_SPARSE", has_sparse ? 1 : 0}},
      std::nullopt, false, {});
  if (splits == 1) {
    return std::make_unique<MlxArray>(std::move(p1.at(0)));
  }

  mx::array lq_arr(static_cast<std::int32_t>(l_q), mx::int32);
  int nb = d / 64;
  auto p2 = k_p2(
      {p1.at(1), p1.at(2), p1.at(3), lq_arr},
      {mx::Shape{1, h_q, l_q, d}},
      {dt},
      {32, nb * h_q, l_q},
      {32, nb, 1},
      {{"T", dt}, {"D", d}, {"SPLITS", splits}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(p2.at(0)));
}

std::unique_ptr<MlxArray> op_qsa_tq4_attention(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale) {
  int l_q = queries.inner.shape(2);
  return op_qsa_tq4_attention_tree(
      queries, k_codes_buf, k_scales_buf, v_codes_buf, v_scales_buf, top_blocks, has_sparse,
      past_len, compress_ratio, scale, static_cast<std::int32_t>(l_q), 0);
}

}  // namespace oxil::bridge
