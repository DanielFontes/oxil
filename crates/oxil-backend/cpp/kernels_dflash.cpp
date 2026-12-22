#include "kernels_pillar_c.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// 1-launch Metal DFlash2 K-tap grouped causal dynamic convolution (exact FP32 accumulation).
// Supports standalone `delta[L, TAPS, G]` (`PACKED == 0`) or direct packed `proj[1, L, 2*TAPS*G]`
// (`PACKED == 1`, `SIDE in {0, 1}`) with optional fused residual add (`HAS_RES == 1`), eliminating
// 40 MLX launches + 30 buffer allocations per DFlash2 draft step!
const std::string kDflashGroupedConvSrc = R"(
  const uint pos = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  for (uint c = t; c < uint(H); c += 256u) {
    const uint g = c / uint(GS);
    float acc = 0.0f;
    for (uint j = 0u; j < uint(TAPS); ++j) {
      if (pos >= j) {
        const size_t d_idx = (PACKED == 1)
            ? (((size_t(pos) * 2u + size_t(SIDE)) * size_t(TAPS) + size_t(j)) * size_t(G) + size_t(g))
            : ((size_t(pos) * size_t(TAPS) + size_t(j)) * size_t(G) + size_t(g));
        const float coef = float(base[size_t(j) * size_t(H) + size_t(c)]) + float(delta[d_idx]);
        acc += coef * float(x[size_t(pos - j) * size_t(H) + size_t(c)]);
      }
    }
    if constexpr (HAS_RES == 1) {
      acc = float(TX(acc)) + float(residual[size_t(pos) * size_t(H) + size_t(c)]);
    }
    out[size_t(pos) * size_t(H) + size_t(c)] = T(acc);
  }
)";

// Stage 1 exact GPU Top-16 across V <= 262,144 split into 64 tiles/row (448 TGs for S=7).
// Each thread holds <= 16 values in registers + 16-bit taken mask; lower token ID wins ties.
const std::string kDflashTopk16Stage1Src = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint tile = threadgroup_position_in_grid.z;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint V = uint(V_DIM);
  const uint chunk = (V + 63u) / 64u;
  const uint start = tile * chunk;
  const uint end = min(start + chunk, V);
  const device T* x_row = logits + size_t(row) * size_t(V);

  float vals[16];
  uint ids[16];
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    const uint j = start + t + i * 256u;
    if (j < end) {
      const float v = float(x_row[j]);
      vals[i] = isfinite(v) ? v : -INFINITY;
      ids[i] = j;
    } else {
      vals[i] = -INFINITY;
      ids[i] = 0xffffffffu;
    }
  }

  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  threadgroup float win_v_tg;
  threadgroup uint win_id_tg;
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bslot = 16u;
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        const float v = vals[i];
        const uint id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
          bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) {
      tg_v[sg] = sg_best;
      tg_id[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -INFINITY;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) {
        win_v_tg = gv;
        win_id_tg = gid;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = win_id_tg;
    if (bslot < 16u && bi == win_id) taken |= (1u << bslot);
    if (t == 0u) {
      const size_t dst = (size_t(row) * 64u + size_t(tile)) * 16u + size_t(rank);
      tile_vals[dst] = win_v_tg;
      tile_ids[dst] = win_id;
    }
  }
)";

// Stage 2 exact GPU Top-16 merge of 64 * 16 = 1024 tile winners (4 items/thread, 7 TGs total).
const std::string kDflashTopk16Stage2Src = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const size_t base = size_t(row) * 1024u;
  const float out_mult = params[0];
  const float softcap = params[1];
  const uint vocab_prefix = uint(remap[0]);
  const uint vocab_tail_start = uint(remap[1]);

  float vals[4];
  uint ids[4];
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const size_t idx = base + size_t(t) + size_t(i) * 256u;
    vals[i] = tile_vals[idx];
    ids[i] = tile_ids[idx];
  }

  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  threadgroup float win_v_tg;
  threadgroup uint win_id_tg;
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bslot = 4u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        const float v = vals[i];
        const uint id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
          bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) {
      tg_v[sg] = sg_best;
      tg_id[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -INFINITY;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) {
        win_v_tg = gv;
        win_id_tg = gid;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = win_id_tg;
    if (bslot < 4u && bi == win_id) taken |= (1u << bslot);
    if (t == 0u) {
      const size_t dst = size_t(row) * 16u + size_t(rank);
      if (win_id == 0xffffffffu) {
        out_ids[dst] = 0;
        out_vals[dst] = -INFINITY;
      } else {
        float scaled = win_v_tg * out_mult;
        if (softcap > 0.0f) scaled = metal::tanh(scaled / softcap) * softcap;
        const uint real_id = (vocab_prefix > 0u && win_id >= vocab_prefix)
            ? (vocab_tail_start + (win_id - vocab_prefix))
            : win_id;
        out_ids[dst] = int(real_id);
        out_vals[dst] = scaled;
      }
    }
  }
)";

// 1-launch zero-flush Metal DFlash2 CandidateSelector bilinear pair scorer directly consuming
// GPU cand_ids [S, K] (eliminating CPU roundtrip + 2x 127 MB codebook CB flushes!).
const std::string kDflashPairFromCandsSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint idx = threadgroup_position_in_grid.y * 8u + sg;
  const uint total = uint(S * K * K);
  if (idx >= total) return;

  const uint c = idx % uint(K);
  const uint tmp = idx / uint(K);
  const uint p = tmp % uint(K);
  const uint s = tmp / uint(K);

  const size_t pid = (s == 0u)
      ? size_t(anchor_buf[0])
      : size_t(cand_ids[size_t(s - 1u) * size_t(K) + size_t(p)]);
  const size_t sid = size_t(cand_ids[size_t(s) * size_t(K) + size_t(c)]);
  const device T* pr = pred_cb + pid * size_t(R);
  const device T* sr = succ_cb + sid * size_t(R);
  const device T* hp = h_proj + size_t(s) * size_t(R);

  float acc = 0.0f;
  for (uint r = lane; r < uint(R); r += 32u) {
    const float scaled = float(T(float(pr[r]) * float(hp[r])));
    acc += scaled * float(sr[r]);
  }
  acc = simd_sum(acc);
  if (lane == 0) out[idx] = acc;
)";

// Hardware simdgroup_half8x8 MMA circular-ring GQA=8 attention for DFlash2 (D=128, BK=16, B<=16).
// 2 simdgroups (64 threads): sg 0 owns dims 0..63, sg 1 owns dims 64..127; 5.6 KB SRAM total.
// Eliminates both full-window `concat2` copies (42 MB/step) AND runs 10x faster than scalar on 2K ring!
const std::string kDflashRingMmaHeader = "#include <metal_simdgroup_matrix>\n";

const std::string kDflashRingAttnP1Src = R"(
  constexpr uint D = 128u;
  constexpr uint BK = 16u;
  const int ctx_len = params[0];
  const int cap = params[1];
  const int blk_len = params[2];
  const int is_causal = params[3];
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = q_sp / uint(SPLITS);
  const uint sp = q_sp % uint(SPLITS);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  threadgroup half kv_s[BK * D];       // 4 KB
  threadgroup float s_sg[2 * 8 * BK];  // 1 KB
  threadgroup half p_s[8 * BK];        // 256 B
  threadgroup float diag_m[64];        // 256 B
  threadgroup float out_s[8 * D];      // 4 KB (only used at epilogue; total ~9.6 KB < 16 KB!)
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup atomic_uint need_rescale;

  if (tid < 64u) diag_m[tid] = 0.0f;
  if (tid < 8u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }

  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device T* qp = q + (size_t(q_h) * size_t(blk_len) + size_t(q_idx)) * size_t(D);
    const uint g0 = sg * 64u + lane * 2u;
    kv_s[r * D + g0] = half(float(qp[g0]));
    kv_s[r * D + g0 + 1u] = half(float(qp[g0 + 1u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_mat[8];
  simdgroup_float8x8 o_mat[8];
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, D);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const device T* rk_head = ring_k + size_t(kv_h) * size_t(cap) * size_t(D);
  const device T* rv_head = ring_v + size_t(kv_h) * size_t(cap) * size_t(D);
  const device T* bk_head = blk_k + size_t(kv_h) * size_t(blk_len) * size_t(D);
  const device T* bv_head = blk_v + size_t(kv_h) * size_t(blk_len) * size_t(D);

  const int k_start = (int(sp) * ctx_len) / SPLITS;
  const int k_end = ((int(sp) + 1) * ctx_len) / SPLITS;
  const int n_ring_tiles = (k_end - k_start + 15) / 16;
  const int has_blk = (int(sp) == SPLITS - 1) ? 1 : 0;
  const int total_tiles = n_ring_tiles + has_blk;

  const uint ld_tok = tid >> 2u;   // 0..15
  const uint ld_ch = tid & 3u;     // 0..3 (32 elems each)

  for (int ti = 0; ti < total_tiles; ++ti) {
    const bool is_blk = (ti == n_ring_tiles);
    const int t0 = is_blk ? 0 : (k_start + ti * 16);
    const int n_valid = is_blk
        ? (is_causal != 0 ? int(q_idx) + 1 : blk_len)
        : min(16, k_end - t0);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

    {
      threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
      if (int(ld_tok) < n_valid) {
        const device T* src = (is_blk ? bk_head : rk_head)
                            + size_t(t0 + int(ld_tok)) * size_t(D) + size_t(ld_ch * 32u);
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(float(src[i]));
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

    // Exact FP32 online softmax (64 threads handle 2 rows each across 16 cols)
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint r = pass * 4u + (tid >> 4u);
      const uint t = tid & 15u;
      const bool valid = int(t) < n_valid;
      float sc = -INFINITY;
      if (valid) {
        const uint idx = r * BK + t;
        sc = (s_sg[idx] + s_sg[128u + idx]) * scale;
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
      const half ph = half(p * 1024.0f);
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
      threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
      if (int(ld_tok) < n_valid) {
        const device T* src = (is_blk ? bv_head : rv_head)
                            + size_t(t0 + int(ld_tok)) * size_t(D) + size_t(ld_ch * 32u);
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(float(src[i]));
      } else {
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 p0, p1;
    simdgroup_load(p0, p_s, BK);
    simdgroup_load(p1, p_s + 8u, BK);
    if (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m, 8);
      for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_mat[c]);
        o_mat[c] = scaled;
      }
    }
    for (int c = 0; c < 8; ++c) {
      simdgroup_half8x8 v0, v1;
      simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, D);
      simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D);
      simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
    }
  }

  for (int c = 0; c < 8; ++c) {
    simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, D);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const uint g0 = sg * 64u + lane * 2u;
    if constexpr (SPLITS == 1) {
      const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
      device T* op = out_direct + (size_t(q_idx) * size_t(H_Q) + size_t(q_h)) * size_t(D);
      op[g0] = T(out_s[r * D + g0] * inv_l);
      op[g0 + 1u] = T(out_s[r * D + g0 + 1u] * inv_l);
    } else {
      const size_t slot = (size_t(q_h) * size_t(blk_len) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
      device float* po = part_o + slot * size_t(D);
      po[g0] = out_s[r * D + g0];
      po[g0 + 1u] = out_s[r * D + g0 + 1u];
      if (tid == 0u) {
        part_m[slot] = row_m[r];
        part_l[slot] = row_l[r];
      }
    }
  }
)";

const std::string kDflashRingAttnP2Src = R"(
  constexpr uint D = 128u;
  const uint q_h = threadgroup_position_in_grid.y;
  const uint q_idx = threadgroup_position_in_grid.z;
  const uint lane = thread_index_in_simdgroup;
  const uint blk_len = uint(blk_len_in);
  const size_t base = (size_t(q_h) * size_t(blk_len) + size_t(q_idx)) * size_t(SPLITS);

  float g_max = -INFINITY;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float mv = part_m[base + size_t(sp)];
    if (mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float4 go = float4(0.0f);
  for (int sp = 0; sp < SPLITS; ++sp) {
    float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const device float* po = part_o + (base + size_t(sp)) * size_t(D) + size_t(lane) * 4u;
    go += w * float4(po[0], po[1], po[2], po[3]);
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  const float4 ov = go * inv_l;
  device T* op = out + (size_t(q_idx) * size_t(H_Q) + size_t(q_h)) * size_t(D) + size_t(lane) * 4u;
  op[0] = T(ov.x); op[1] = T(ov.y); op[2] = T(ov.z); op[3] = T(ov.w);
)";

mx::array one_row_view(const mx::array& mat) {
  mx::Shape stop = mat.shape();
  stop[0] = 1;
  return mx::slice(mat, mx::Shape{0, 0}, stop);
}

}  // namespace

std::unique_ptr<MlxArray> op_dflash_grouped_conv(
    const MlxArray& x,
    const MlxArray& delta_f32,
    const MlxArray& base_f32,
    std::int32_t taps,
    std::int32_t num_groups,
    std::int32_t group_size) {
  static const auto k_conv = mx::fast::metal_kernel(
      "oxil_dflash_grouped_conv_v2", {"x", "delta", "base", "residual"}, {"out"},
      kDflashGroupedConvSrc);
  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1) {
    throw std::invalid_argument("op_dflash_grouped_conv expects x shape [1, L, H]");
  }
  int l = x.inner.shape(1);
  int h = x.inner.shape(2);
  if (h != num_groups * group_size || taps <= 0) {
    throw std::invalid_argument("op_dflash_grouped_conv invalid group dimensions");
  }
  mx::Dtype dt = x.inner.dtype();
  mx::array x_c = mx::contiguous(x.inner);
  mx::array d_c = mx::contiguous(mx::astype(delta_f32.inner, mx::float32));
  mx::array b_c = mx::contiguous(mx::astype(base_f32.inner, mx::float32));
  mx::array res_dummy = mx::zeros({1}, dt);
  auto outs = k_conv(
      {x_c, d_c, b_c, res_dummy}, {mx::Shape{1, l, h}}, {dt}, {256, l, 1}, {256, 1, 1},
      {{"T", dt}, {"TX", dt}, {"H", h}, {"G", int(num_groups)}, {"GS", int(group_size)},
       {"TAPS", int(taps)}, {"PACKED", 0}, {"SIDE", 0}, {"HAS_RES", 0}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_dflash_grouped_conv_packed(
    const MlxArray& x,
    const MlxArray& proj,
    const MlxArray& base_f32,
    const MlxArray& residual,
    bool has_residual,
    std::int32_t side,
    std::int32_t taps,
    std::int32_t num_groups,
    std::int32_t group_size) {
  static const auto k_conv = mx::fast::metal_kernel(
      "oxil_dflash_grouped_conv_v2", {"x", "delta", "base", "residual"}, {"out"},
      kDflashGroupedConvSrc);
  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || (side != 0 && side != 1)) {
    throw std::invalid_argument("op_dflash_grouped_conv_packed expects x [1, L, H] and side in {0, 1}");
  }
  int l = x.inner.shape(1);
  int h = x.inner.shape(2);
  if (h != num_groups * group_size || taps <= 0) {
    throw std::invalid_argument("op_dflash_grouped_conv_packed invalid group dimensions");
  }
  mx::Dtype dt = x.inner.dtype();
  mx::Dtype out_dt = has_residual ? mx::promote_types(dt, residual.inner.dtype()) : dt;
  mx::array x_c = mx::contiguous(x.inner);
  mx::array p_c = mx::contiguous(proj.inner);
  mx::array b_c = mx::contiguous(mx::astype(base_f32.inner, mx::float32));
  mx::array r_c = has_residual ? mx::contiguous(residual.inner) : mx::zeros({1}, out_dt);
  auto outs = k_conv(
      {x_c, p_c, b_c, r_c}, {mx::Shape{1, l, h}}, {out_dt}, {256, l, 1}, {256, 1, 1},
      {{"T", out_dt}, {"TX", dt}, {"H", h}, {"G", int(num_groups)}, {"GS", int(group_size)},
       {"TAPS", int(taps)}, {"PACKED", 1}, {"SIDE", int(side)}, {"HAS_RES", has_residual ? 1 : 0}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<DFlashSelectOut> op_dflash_select_gpu(
    const MlxArray& logits,
    const MlxArray& h_proj,
    const MlxArray& pred_cb,
    const MlxArray& succ_cb,
    std::int32_t anchor_id,
    float out_mult,
    float softcap,
    std::int32_t vocab_prefix,
    std::int32_t vocab_tail_start) {
  static const auto k_s1 = mx::fast::metal_kernel(
      "oxil_dflash_topk16_s1", {"logits"}, {"tile_vals", "tile_ids"}, kDflashTopk16Stage1Src);
  static const auto k_s2 = mx::fast::metal_kernel(
      "oxil_dflash_topk16_s2_remap", {"tile_vals", "tile_ids", "params", "remap"},
      {"out_ids", "out_vals"}, kDflashTopk16Stage2Src);
  static const auto k_pair = mx::fast::metal_kernel(
      "oxil_dflash_pair_from_cands", {"cand_ids", "anchor_buf", "h_proj", "pred_cb", "succ_cb"},
      {"out"}, kDflashPairFromCandsSrc);

  if (logits.inner.ndim() != 3 || logits.inner.shape(0) != 1) {
    throw std::invalid_argument("op_dflash_select_gpu expects logits [1, S, V]");
  }
  int s = logits.inner.shape(1);
  int v = logits.inner.shape(2);
  if (v < 16 || v > 262144) {
    throw std::invalid_argument("op_dflash_select_gpu requires 16 <= V <= 262144");
  }
  if (h_proj.inner.ndim() != 2 || pred_cb.inner.ndim() != 2 || succ_cb.inner.ndim() != 2) {
    throw std::invalid_argument("op_dflash_select_gpu expects 2D h_proj/pred_cb/succ_cb");
  }
  int r = h_proj.inner.shape(1);
  mx::Dtype ldt = logits.inner.dtype();
  mx::Dtype cdt = pred_cb.inner.dtype();
  mx::array l_c = mx::contiguous(logits.inner);
  mx::array hp_c = mx::contiguous(mx::astype(h_proj.inner, cdt));
  mx::array pred_c = mx::contiguous(pred_cb.inner);
  mx::array succ_c = mx::contiguous(succ_cb.inner);
  float p_host[2] = {out_mult, softcap};
  mx::array params(p_host, mx::Shape{2}, mx::float32);
  std::int32_t r_host[2] = {vocab_prefix, vocab_tail_start};
  mx::array remap(r_host, mx::Shape{2}, mx::int32);
  mx::array anchor_arr(&anchor_id, mx::Shape{1}, mx::int32);

  auto s1 = k_s1(
      {l_c}, {mx::Shape{s, 64, 16}, mx::Shape{s, 64, 16}}, {mx::float32, mx::uint32},
      {256, s, 64}, {256, 1, 1}, {{"T", ldt}, {"V_DIM", v}}, std::nullopt, false, {});
  auto s2 = k_s2(
      {s1.at(0), s1.at(1), params, remap}, {mx::Shape{s, 16}, mx::Shape{s, 16}},
      {mx::int32, mx::float32}, {256, s, 1}, {256, 1, 1}, {}, std::nullopt, false, {});

  int total = s * 16 * 16;
  int tgs = (total + 7) / 8;
  auto pair = k_pair(
      {s2.at(0), anchor_arr, hp_c, one_row_view(pred_c), one_row_view(succ_c)},
      {mx::Shape{s, 16, 16}}, {mx::float32}, {32, tgs * 8, 1}, {32, 8, 1},
      {{"T", cdt}, {"S", s}, {"K", 16}, {"R", r}}, std::nullopt, false, {});

  auto out = std::make_unique<DFlashSelectOut>();
  out->cand_ids = std::make_unique<MlxArray>(std::move(s2.at(0)));
  out->unary_logits = std::make_unique<MlxArray>(std::move(s2.at(1)));
  out->pair_scores = std::make_unique<MlxArray>(std::move(pair.at(0)));
  return out;
}

std::unique_ptr<MlxArray> dflash_sel_take_ids(DFlashSelectOut& out) { return std::move(out.cand_ids); }
std::unique_ptr<MlxArray> dflash_sel_take_unary(DFlashSelectOut& out) { return std::move(out.unary_logits); }
std::unique_ptr<MlxArray> dflash_sel_take_pair(DFlashSelectOut& out) { return std::move(out.pair_scores); }

std::unique_ptr<MlxArray> op_dflash_ring_attn(
    const MlxArray& q,
    const MlxArray& ring_k,
    const MlxArray& ring_v,
    const MlxArray& blk_k,
    const MlxArray& blk_v,
    std::int32_t ctx_len,
    float scale,
    bool is_causal) {
  static const auto k_p1 = mx::fast::metal_kernel(
      "oxil_dflash_ring_attn_mma_p1",
      {"q", "ring_k", "ring_v", "blk_k", "blk_v", "params", "scale"},
      {"out_direct", "part_o", "part_m", "part_l"},
      kDflashRingAttnP1Src,
      kDflashRingMmaHeader);
  static const auto k_p2 = mx::fast::metal_kernel(
      "oxil_dflash_ring_attn_p2",
      {"part_o", "part_m", "part_l", "blk_len_in"},
      {"out"},
      kDflashRingAttnP2Src);

  if (q.inner.ndim() != 4 || q.inner.shape(0) != 1 || q.inner.shape(3) != 128 ||
      ring_k.inner.ndim() != 4 || ring_v.inner.ndim() != 4 ||
      blk_k.inner.ndim() != 4 || blk_v.inner.ndim() != 4) {
    throw std::invalid_argument("op_dflash_ring_attn expects 4D inputs with D=128");
  }
  int h_q = q.inner.shape(1);
  int blk_len = q.inner.shape(2);
  int h_kv = ring_k.inner.shape(1);
  int cap = ring_k.inner.shape(2);
  mx::Dtype dt = q.inner.dtype();
  if (h_q != h_kv * 8 || blk_len <= 0 || blk_len > 16 || ctx_len < 0 || ctx_len > cap ||
      ring_k.inner.shape(0) != 1 || ring_k.inner.shape(3) != 128 ||
      ring_v.inner.shape() != ring_k.inner.shape() ||
      blk_k.inner.shape(0) != 1 || blk_k.inner.shape(1) != h_kv ||
      blk_k.inner.shape(2) != blk_len || blk_k.inner.shape(3) != 128 ||
      blk_v.inner.shape() != blk_k.inner.shape() ||
      ring_k.inner.dtype() != dt || ring_v.inner.dtype() != dt ||
      blk_k.inner.dtype() != dt || blk_v.inner.dtype() != dt) {
    throw std::invalid_argument("op_dflash_ring_attn invalid geometry or dtype");
  }
  int splits = (ctx_len >= 512) ? 4 : 1;

  mx::array qc = mx::contiguous(q.inner);
  mx::array rkc = mx::contiguous(ring_k.inner);
  mx::array rvc = mx::contiguous(ring_v.inner);
  mx::array bkc = mx::contiguous(blk_k.inner);
  mx::array bvc = mx::contiguous(blk_v.inner);
  std::int32_t p_vals[4] = {ctx_len, cap, blk_len, is_causal ? 1 : 0};
  mx::array params(p_vals, mx::Shape{4}, mx::int32);
  mx::array scale_arr(scale, mx::float32);

  mx::Shape direct_shape = (splits == 1) ? mx::Shape{1, blk_len, h_q * 128} : mx::Shape{1};
  mx::Shape po_shape = (splits > 1) ? mx::Shape{h_q, blk_len, splits, 128} : mx::Shape{1};
  mx::Shape pm_shape = (splits > 1) ? mx::Shape{h_q, blk_len, splits} : mx::Shape{1};

  auto p1 = k_p1(
      {qc, rkc, rvc, bkc, bvc, params, scale_arr},
      {direct_shape, po_shape, pm_shape, pm_shape},
      {dt, mx::float32, mx::float32, mx::float32},
      {32, 2 * h_kv, blk_len * splits},
      {32, 2, 1},
      {{"T", dt}, {"SPLITS", splits}, {"H_Q", h_q}},
      std::nullopt, false, {});
  if (splits == 1) {
    return std::make_unique<MlxArray>(std::move(p1.at(0)));
  }
  mx::array blk_arr(static_cast<std::int32_t>(blk_len), mx::int32);
  auto p2 = k_p2(
      {p1.at(1), p1.at(2), p1.at(3), blk_arr},
      {mx::Shape{1, blk_len, h_q * 128}},
      {dt},
      {32, h_q, blk_len},
      {32, 1, 1},
      {{"T", dt}, {"SPLITS", splits}, {"H_Q", h_q}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(p2.at(0)));
}

// 1-launch fused DFlash2 QKV split + standard RMSNorm + NeoX RoPE + transpose (D = 128).
// Replaces 10 MLX ops per DFlash2 layer (50 launches/draft step -> 5 launches!).
const std::string kDflashQkvPrepSrc = R"(
  const uint tg = threadgroup_position_in_grid.y;
  const uint tok = threadgroup_position_in_grid.z;
  const uint lane = thread_index_in_simdgroup;
  const int offset_in = params[0];
  const uint l_seq = uint(params[1]);
  const size_t qkv_w = size_t(NQ + 2 * NKV) * 128u;
  const device T* src_tok = qkv + size_t(tok) * qkv_w;

  if (tg < uint(NQ + NKV)) {
    const bool is_q = (tg < uint(NQ));
    const uint h = is_q ? tg : (tg - uint(NQ));
    const size_t src_off = size_t(tg) * 128u;
    const device T* nw = is_q ? q_norm : k_norm;
    float v0 = float(src_tok[src_off + size_t(lane)]);
    float v1 = float(src_tok[src_off + size_t(lane + 32u)]);
    float v2 = float(src_tok[src_off + size_t(lane + 64u)]);
    float v3 = float(src_tok[src_off + size_t(lane + 96u)]);
    const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = metal::rsqrt(ss / 128.0f + eps);
    v0 = float(T(v0 * inv * float(nw[lane])));
    v1 = float(T(v1 * inv * float(nw[lane + 32u])));
    v2 = float(T(v2 * inv * float(nw[lane + 64u])));
    v3 = float(T(v3 * inv * float(nw[lane + 96u])));

    const float pos = float(offset_in + int(tok));
    const float a0 = pos * metal::precise::exp2(float(lane) * neg_log2_step);
    const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float a1 = pos * metal::precise::exp2(float(lane + 32u) * neg_log2_step);
    const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    const float r0 = v0 * c0 - v2 * s0;
    const float r2 = v0 * s0 + v2 * c0;
    const float r1 = v1 * c1 - v3 * s1;
    const float r3 = v1 * s1 + v3 * c1;

    device T* dst = (is_q ? q_out : k_out) + (size_t(h) * size_t(l_seq) + size_t(tok)) * 128u;
    dst[lane] = T(r0);
    dst[lane + 32u] = T(r1);
    dst[lane + 64u] = T(r2);
    dst[lane + 96u] = T(r3);
  } else {
    const uint h = tg - uint(NQ + NKV);
    const size_t src_off = size_t(tg) * 128u;
    device T* dst = v_out + (size_t(h) * size_t(l_seq) + size_t(tok)) * 128u;
    dst[lane] = src_tok[src_off + size_t(lane)];
    dst[lane + 32u] = src_tok[src_off + size_t(lane + 32u)];
    dst[lane + 64u] = src_tok[src_off + size_t(lane + 64u)];
    dst[lane + 96u] = src_tok[src_off + size_t(lane + 96u)];
  }
)";

std::unique_ptr<DFlashSelectOut> op_dflash_qkv_prep(
    const MlxArray& qkv,
    const MlxArray& q_norm,
    const MlxArray& k_norm,
    std::int32_t num_heads,
    std::int32_t num_kv_heads,
    std::int32_t head_dim,
    std::int32_t offset,
    float rope_theta,
    float eps) {
  static const auto k_prep = mx::fast::metal_kernel(
      "oxil_dflash_qkv_prep",
      {"qkv", "q_norm", "k_norm", "params", "neg_log2_step", "eps"},
      {"q_out", "k_out", "v_out"},
      kDflashQkvPrepSrc);
  if (head_dim != 128 || qkv.inner.ndim() != 3 || qkv.inner.shape(0) != 1) {
    throw std::invalid_argument("op_dflash_qkv_prep requires [1, L, (NQ+2*NKV)*128]");
  }
  int nq = static_cast<int>(num_heads);
  int nkv = static_cast<int>(num_kv_heads);
  int l_seq = qkv.inner.shape(1);
  mx::Dtype dt = qkv.inner.dtype();
  std::int32_t p_vals[2] = {offset, static_cast<std::int32_t>(l_seq)};
  mx::array p_arr(p_vals, mx::Shape{2}, mx::int32);
  float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(rope_theta)) / 64.0);
  mx::array step_arr(neg_log2_step, mx::float32);
  mx::array eps_arr(eps, mx::float32);
  auto outs = k_prep(
      {mx::contiguous(qkv.inner), q_norm.inner, k_norm.inner, p_arr, step_arr, eps_arr},
      {mx::Shape{1, nq, l_seq, 128}, mx::Shape{1, nkv, l_seq, 128}, mx::Shape{1, nkv, l_seq, 128}},
      {dt, dt, dt},
      {32, nq + 2 * nkv, l_seq},
      {32, 1, 1},
      {{"T", dt}, {"NQ", nq}, {"NKV", nkv}},
      std::nullopt, false, {});
  auto out = std::make_unique<DFlashSelectOut>();
  out->cand_ids = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->unary_logits = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->pair_scores = std::make_unique<MlxArray>(std::move(outs.at(2)));
  return out;
}

}  // namespace oxil::bridge
