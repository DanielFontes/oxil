#include "kernels_pillar_c.hpp"
#include "kernels_tq4_common.hpp"

#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kMmaHeader =
    "#include <metal_simdgroup_matrix>\n" + kTq4Header;

// Zero-spill GQA=8 simdgroup_matrix MMA sparse/dense TQ4 attention (D=256, BK=16 = 4 blocks).
// 4 simdgroups (128 threads): sg = 0..3 owns Hadamard block b = sg (64 dims = 8 MMA cols).
// Supports SPLITS == 1 (direct output, prefill) and SPLITS > 1 (split-K partial output, decode/verify)
// so L=1 and L=2..8 execute identical per-query MMA tiles with 0-ULP bit-exact parity!
const std::string kTq4MmaSrc = R"(
  constexpr uint D = 256u;
  constexpr uint BK = 16u;
  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const int trunk_len = params[4];
  const int fork_idx = params[5];
  const bool has_fork = (trunk_len < int(l_q));
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = (SPLITS == 1) ? q_sp : (q_sp / uint(SPLITS));
  const uint sp = (SPLITS == 1) ? 0u : (q_sp % uint(SPLITS));
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  threadgroup uint32_t smem[2048];      // 8 KB: K[16,256] -> V[16,256] half -> O[8,256] f32
  threadgroup half* kv_s = reinterpret_cast<threadgroup half*>(smem);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(smem);
  threadgroup float s_sg[4 * 8 * 16];   // 2 KB: [sg][8][16]
  threadgroup half p_s[8 * 16];         // 256 B
  threadgroup float diag_m[64];         // 256 B (total ~10.5 KB < 16 KB occupancy sweet spot!)
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup int tile_blks[4];
  threadgroup atomic_uint need_rescale;

  if (tid < 64u) diag_m[tid] = 0.0f;
  if (tid < 8u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }

  // Transform Q[0..7, sg*64..sg*64+63] into Hadamard domain once and load into q_mat[0..7].
  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    const uint g0 = sg * 64u + lane * 2u;
    float qa = float(qp[g0]) * oxil_tq4_sign(g0);
    float qb = float(qp[g0 + 1u]) * oxil_tq4_sign(g0 + 1u);
    oxil_fwht64(qa, qb, lane);
    kv_s[r * D + g0] = half(qa);
    kv_s[r * D + g0 + 1u] = half(qb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_mat[8];
  simdgroup_float8x8 o_mat[8];
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, D);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const int q_end = past_len + int(q_idx) + 1;
  const int complete_blks = has_fork ? (past_len / 4) : (q_end / 4);
  const int tail_start = complete_blks * 4;
  const int tail_len = q_end - tail_start;
  const bool is_alt_q = has_fork && (int(q_idx) >= trunk_len);
  const int n_blks = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int n_tiles = (n_blks + 3) / 4;
  const int ti_start = (int(sp) * n_tiles) / SPLITS;
  const int ti_end = ((int(sp) + 1) * n_tiles) / SPLITS;
  const bool run_tail = (int(sp) == SPLITS - 1) && (tail_len > 0);
  const int ti_loop_end = ti_end + (run_tail ? 1 : 0);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(k_cap) * 128u;
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(k_cap) * 4u;
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(k_cap) * 128u;
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(k_cap) * 4u;

  for (int ti = ti_start; ti < ti_loop_end; ++ti) {
    const bool is_tail = run_tail && (ti == ti_end);
    if (tid < 4u) {
      const int bi = ti * 4 + int(tid);
      tile_blks[tid] = is_tail ? 0 : ((bi >= n_blks) ? -1
          : ((HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi));
    }
    // Synchronize all 4 simdgroups from the previous iteration's line-209 `need_rescale` read
    // BEFORE tid 0 clears `need_rescale` for this tile (eliminating the WAR race on sg 1..3).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

    // Cooperative K unpack in native FP16 (zero FP32->FP16 casts; cached tile_blks).
    {
      const uint tok = tid >> 3u;
      const uint ch = tid & 7u;
      const int blk = tile_blks[tok >> 2u];
      const bool base_valid = is_tail
          ? (int(tok) < tail_len)
          : (blk >= 0 && (!has_fork || blk < complete_blks));
      const size_t tpos = is_tail
          ? (size_t(tail_start) + size_t(tok))
          : (size_t(blk) * 4u + size_t(tok & 3u));
      const bool masked_trunk = is_alt_q
          && (int(tpos) > past_len + fork_idx) && (int(tpos) < past_len + trunk_len);
      const bool valid = base_valid && !masked_trunk;
      threadgroup half* dst = kv_s + tok * D + ch * 32u;
      if (valid) {
        const uint hb = ch >> 1u;
        const uint hhalf = ch & 1u;
        const half sk = ks_head[tpos * 4u + hb];
        const device uchar4* kp = reinterpret_cast<const device uchar4*>(
            kc_head + tpos * 128u + hb * 32u + hhalf * 16u);
        for (uint j = 0u; j < 4u; ++j) {
          uchar4 b4 = kp[j];
          dst[j * 8u + 0u] = kTq4CentroidsH[b4.x & 0x0Fu] * sk;
          dst[j * 8u + 1u] = kTq4CentroidsH[b4.x >> 4] * sk;
          dst[j * 8u + 2u] = kTq4CentroidsH[b4.y & 0x0Fu] * sk;
          dst[j * 8u + 3u] = kTq4CentroidsH[b4.y >> 4] * sk;
          dst[j * 8u + 4u] = kTq4CentroidsH[b4.z & 0x0Fu] * sk;
          dst[j * 8u + 5u] = kTq4CentroidsH[b4.z >> 4] * sk;
          dst[j * 8u + 6u] = kTq4CentroidsH[b4.w & 0x0Fu] * sk;
          dst[j * 8u + 7u] = kTq4CentroidsH[b4.w >> 4] * sk;
        }
      } else {
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int c = 0; c < 8; ++c) {
      simdgroup_half8x8 k0, k1;
      simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, D, ulong2(0, 0), true);
      simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
      simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
    }
    simdgroup_store(s0, s_sg + sg * 128u, BK);
    simdgroup_store(s1, s_sg + sg * 128u + 8u, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP32 online softmax (128 threads = 8 rows x 16 cols) + cooperative V unpack!
    {
      const uint r = tid >> 4u;
      const uint t = tid & 15u;
      const int blk = tile_blks[t >> 2u];
      const bool base_valid = is_tail
          ? (int(t) < tail_len)
          : (blk >= 0 && (!has_fork || blk < complete_blks));
      const int tpos_s = is_tail ? (tail_start + int(t)) : (blk * 4 + int(t & 3u));
      const bool masked_trunk = is_alt_q
          && (tpos_s > past_len + fork_idx) && (tpos_s < past_len + trunk_len);
      const bool valid = base_valid && !masked_trunk;
      float sc = -INFINITY;
      if (valid) {
        const uint idx = r * BK + t;
        sc = (s_sg[idx] + s_sg[128u + idx] + s_sg[256u + idx] + s_sg[384u + idx]) * scale;
      }
      float tmax = sc;
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 8));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 4));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 2));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 1));
      const float old_m = row_m[r];
      const float new_m = metal::max(old_m, tmax);
      const float alpha = (old_m == -INFINITY) ? 0.0f : metal::exp(old_m - new_m);
      const float p = (sc == -INFINITY) ? 0.0f : metal::exp(sc - new_m);
      const half ph = half(p);
      float tsum = float(ph);
      tsum += simd_shuffle_xor(tsum, 8);
      tsum += simd_shuffle_xor(tsum, 4);
      tsum += simd_shuffle_xor(tsum, 2);
      tsum += simd_shuffle_xor(tsum, 1);
      p_s[r * BK + t] = ph;
      if (t == 0u) {
        if (old_m != -INFINITY && new_m > old_m) {
          atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
        }
        diag_m[r * 8u + r] = alpha;
        row_m[r] = new_m;
        row_l[r] = row_l[r] * alpha + tsum;
      }
    }
    {
      const uint tok = tid >> 3u;
      const uint ch = tid & 7u;
      const int blk = tile_blks[tok >> 2u];
      const bool base_valid = is_tail
          ? (int(tok) < tail_len)
          : (blk >= 0 && (!has_fork || blk < complete_blks));
      const size_t tpos = is_tail
          ? (size_t(tail_start) + size_t(tok))
          : (size_t(blk) * 4u + size_t(tok & 3u));
      const bool masked_trunk = is_alt_q
          && (int(tpos) > past_len + fork_idx) && (int(tpos) < past_len + trunk_len);
      const bool valid = base_valid && !masked_trunk;
      threadgroup half* dst = kv_s + tok * D + ch * 32u;
      if (valid) {
        const uint hb = ch >> 1u;
        const uint hhalf = ch & 1u;
        const half sv = vs_head[tpos * 4u + hb];
        const device uchar4* vp = reinterpret_cast<const device uchar4*>(
            vc_head + tpos * 128u + hb * 32u + hhalf * 16u);
        for (uint j = 0u; j < 4u; ++j) {
          uchar4 b4 = vp[j];
          dst[j * 8u + 0u] = kTq4CentroidsH[b4.x & 0x0Fu] * sv;
          dst[j * 8u + 1u] = kTq4CentroidsH[b4.x >> 4] * sv;
          dst[j * 8u + 2u] = kTq4CentroidsH[b4.y & 0x0Fu] * sv;
          dst[j * 8u + 3u] = kTq4CentroidsH[b4.y >> 4] * sv;
          dst[j * 8u + 4u] = kTq4CentroidsH[b4.z & 0x0Fu] * sv;
          dst[j * 8u + 5u] = kTq4CentroidsH[b4.z >> 4] * sv;
          dst[j * 8u + 6u] = kTq4CentroidsH[b4.w & 0x0Fu] * sv;
          dst[j * 8u + 7u] = kTq4CentroidsH[b4.w >> 4] * sv;
        }
      } else {
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 p0, p1;
    simdgroup_load(p0, p_s, BK);
    simdgroup_load(p1, p_s + 8u, BK);
    const bool do_scale = (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u);
    if (do_scale) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m, 8);
      for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_mat[c]);
        simdgroup_half8x8 v0, v1;
        simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, D);
        simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D);
        simdgroup_multiply_accumulate(scaled, p0, v0, scaled);
        simdgroup_multiply_accumulate(scaled, p1, v1, scaled);
        o_mat[c] = scaled;
      }
    } else {
      for (int c = 0; c < 8; ++c) {
        simdgroup_half8x8 v0, v1;
        simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, D);
        simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D);
        simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
        simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (SPLITS == 1) {
    if (tid < 8u) {
      float lv = row_l[tid];
      diag_m[tid * 8u + tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, diag_m, 8);
    for (int c = 0; c < 8; ++c) {
      simdgroup_float8x8 norm_o;
      simdgroup_multiply(norm_o, inv_diag, o_mat[c]);
      simdgroup_store(norm_o, out_s + sg * 64u + uint(c) * 8u, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
      const uint g0 = sg * 64u + lane * 2u;
      float a = out_s[r * D + g0];
      float b = out_s[r * D + g0 + 1u];
      oxil_fwht64(a, b, lane);
      const uint q_h = kv_h * 8u + r;
      device T* op = out + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
      op[g0] = T(a * oxil_tq4_sign(g0));
      op[g0 + 1u] = T(b * oxil_tq4_sign(g0 + 1u));
    }
  } else {
    for (int c = 0; c < 8; ++c) {
      simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
      const uint q_h = kv_h * 8u + r;
      const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
      const uint g0 = sg * 64u + lane * 2u;
      device float* po = part_o + slot * size_t(D);
      po[g0] = out_s[r * D + g0];
      po[g0 + 1u] = out_s[r * D + g0 + 1u];
      if (sg == 0u && lane == 0u) {
        part_m[slot] = row_m[r];
        part_l[slot] = row_l[r];
      }
    }
  }
)";

// Pass 2 for split-K MMA: reduces SPLITS in FP32 Hadamard domain and applies ONE inverse H_64.
const std::string kTq4MmaP2Src = R"(
  constexpr uint D = 256u;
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

std::unique_ptr<MlxArray> op_qsa_tq4_attention_mma_tree(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    float scale,
    std::int32_t trunk_len,
    std::int32_t fork_idx) {
  static const auto k_mma = mx::fast::metal_kernel(
      "oxil_qsa_tq4_mma",
      {"q", "k_codes", "k_scales", "v_codes", "v_scales", "top_blocks", "params", "scale"},
      {"out", "part_o", "part_m", "part_l"},
      kTq4MmaSrc,
      kMmaHeader);
  static const auto k_p2 = mx::fast::metal_kernel(
      "oxil_qsa_tq4_mma_p2",
      {"part_o", "part_m", "part_l", "l_q_in"},
      {"out"},
      kTq4MmaP2Src,
      kTq4Header);

  mx::Dtype dt = queries.inner.dtype();
  int h_q = queries.inner.shape(1);
  int l_q = queries.inner.shape(2);
  int h_kv = k_codes_buf.inner.shape(1);
  int k_cap = k_codes_buf.inner.shape(2);
  int k_sel = has_sparse ? top_blocks.inner.shape(1) : 1;
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (tl < 1 || tl > l_q || fi < 0 || fi >= tl || (tl < l_q && l_q > 8)) {
    throw std::invalid_argument("op_qsa_tq4_attention_mma_tree invalid tree parameters");
  }
  int n_blks_est = has_sparse ? k_sel : ((past_len + l_q) / 4);
  int splits = (l_q <= 8 && n_blks_est >= 64) ? 4 : 1;

  std::int32_t p_vals[6] = {l_q, k_cap, k_sel, past_len, trunk_len, fork_idx};
  mx::array params(p_vals, mx::Shape{6}, mx::int32);
  mx::array scale_arr(scale, mx::float32);
  mx::array tb_arg = has_sparse ? top_blocks.inner : mx::zeros(mx::Shape{1}, mx::int32);

  mx::Shape direct_shape = (splits == 1) ? mx::Shape{1, h_q, l_q, 256} : mx::Shape{1};
  mx::Shape po_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits, 256} : mx::Shape{1};
  mx::Shape pm_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits} : mx::Shape{1};

  auto res = k_mma(
      {queries.inner, k_codes_buf.inner, k_scales_buf.inner, v_codes_buf.inner,
       v_scales_buf.inner, tb_arg, params, scale_arr},
      {direct_shape, po_shape, pm_shape, pm_shape},
      {dt, mx::float32, mx::float32, mx::float32},
      {32, 4 * h_kv, l_q * splits},
      {32, 4, 1},
      {{"T", dt}, {"HAS_SPARSE", has_sparse ? 1 : 0}, {"SPLITS", splits}},
      std::nullopt, false, {});
  if (splits == 1) {
    return std::make_unique<MlxArray>(std::move(res.at(0)));
  }

  mx::array lq_arr(static_cast<std::int32_t>(l_q), mx::int32);
  auto p2 = k_p2(
      {res.at(1), res.at(2), res.at(3), lq_arr},
      {mx::Shape{1, h_q, l_q, 256}},
      {dt},
      {32, 4 * h_q, l_q},
      {32, 4, 1},
      {{"T", dt}, {"SPLITS", splits}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(p2.at(0)));
}

std::unique_ptr<MlxArray> op_qsa_tq4_attention_mma(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    float scale) {
  int l_q = queries.inner.shape(2);
  return op_qsa_tq4_attention_mma_tree(
      queries, k_codes_buf, k_scales_buf, v_codes_buf, v_scales_buf, top_blocks, has_sparse,
      past_len, scale, static_cast<std::int32_t>(l_q), 0);
}

}  // namespace oxil::bridge
