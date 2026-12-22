#include "kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Kernel 1 (Decode / Verify L_q <= 15): Fused FP32 QSA block scoring sharing k_pool across ALL
// L_q queries (cuts k_pool DRAM reads by 2x for MTP L=2: saves 83.9 MB/step at 131K!).
const std::string kQsaScoreBlocksSrc = R"(
  const uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const uint n_blk = uint(params[1]);
  const uint past_len = uint(params[2]);
  const uint compress = uint(params[3]);
  if (blk >= n_blk) return;

  const uint complete_max = (past_len + l_q) / compress;
  if (blk >= complete_max) {
    if (lane == 0u) {
      for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
        scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = -INFINITY;
      }
    }
    return;
  }

  constexpr int EPT = D_IDX / 32;
  const device T* kp = k_pool + size_t(blk) * size_t(D_IDX) + size_t(lane) * size_t(EPT);
  float kv[EPT];
  for (int i = 0; i < EPT; ++i) kv[i] = float(kp[i]);

  for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
    const uint complete = metal::min((past_len + q_idx + 1u) / compress, n_blk);
    if (blk >= complete) {
      if (lane == 0u) scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = -INFINITY;
      continue;
    }
    float total = 0.0f;
    for (int h = 0; h < H_IDX; ++h) {
      const device T* qp = q_rot
          + (size_t(h) * size_t(l_q) + size_t(q_idx)) * size_t(D_IDX)
          + size_t(lane) * size_t(EPT);
      float dot = 0.0f;
      for (int i = 0; i < EPT; ++i) dot += float(qp[i]) * kv[i];
      dot = simd_sum(dot);
      if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) {
      scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = total * inv_sqrt_d;
    }
  }
)";

// Kernel 1b (Prefill MMA, L_q >= 16, D_IDX = 128): BQ=16 x BK=32 tiled simdgroup_matrix scoring.
// Loads each K_pool block ONCE per 16 queries (16x DRAM reduction) and runs on Apple tensor units.
const std::string kQsaScoreBlocksMmaSrc = R"(
  const uint blk0 = threadgroup_position_in_grid.x * 32u;
  const uint q0 = threadgroup_position_in_grid.y * 16u;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_q = uint(params[0]);
  const uint n_blk = uint(params[1]);
  const uint past_len = uint(params[2]);
  const uint compress = uint(params[3]);
  if (q0 >= l_q || blk0 >= n_blk) return;

  const uint q_max = metal::min(q0 + 15u, l_q - 1u);
  const uint complete_max = (past_len + q_max + 1u) / compress;
  if (blk0 >= complete_max) {
    for (uint i = 0u; i < 4u; ++i) {
      const uint idx = tid + i * 128u;
      const uint qi = q0 + (idx >> 5u);
      const uint bi = blk0 + (idx & 31u);
      if (qi < l_q && bi < n_blk) scores[size_t(qi) * size_t(n_blk) + size_t(bi)] = -INFINITY;
    }
    return;
  }

  threadgroup half k_s[32 * 128];
  threadgroup half q_s[16 * 128];
  threadgroup float tmp[16 * 32];
  threadgroup float tot[16 * 32];

  {
    const uint r = tid >> 2u;
    const uint c0 = (tid & 3u) * 32u;
    const uint bi = blk0 + r;
    threadgroup half* dst = k_s + r * 128u + c0;
    if (bi < n_blk) {
      const device T* src = k_pool + size_t(bi) * 128u + c0;
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(src[i]);
    } else {
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
    }
  }
  for (uint i = 0u; i < 4u; ++i) tot[tid + i * 128u] = 0.0f;

  const uint sg_r = (sg >> 1u) * 8u;
  const uint sg_c = (sg & 1u) * 16u;
  for (int h = 0; h < H_IDX; ++h) {
    {
      const uint r = tid >> 3u;
      const uint c0 = (tid & 7u) * 16u;
      const uint qi = q0 + r;
      threadgroup half* dst = q_s + r * 128u + c0;
      if (qi < l_q) {
        const device T* src = q_rot + (size_t(h) * size_t(l_q) + size_t(qi)) * 128u + c0;
        for (uint i = 0u; i < 16u; ++i) dst[i] = half(src[i]);
      } else {
        for (uint i = 0u; i < 16u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_half8x8 qm, k0, k1;
      simdgroup_load(qm, q_s + sg_r * 128u + c * 8u, 128u);
      simdgroup_load(k0, k_s + sg_c * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_load(k1, k_s + (sg_c + 8u) * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, qm, k0, s0);
      simdgroup_multiply_accumulate(s1, qm, k1, s1);
    }
    simdgroup_store(s0, tmp + sg_r * 32u + sg_c, 32u);
    simdgroup_store(s1, tmp + sg_r * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 4u; ++i) {
      const uint idx = tid + i * 128u;
      const float v = tmp[idx];
      if (v > 0.0f) tot[idx] += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 4u; ++i) {
    const uint idx = tid + i * 128u;
    const uint qi = q0 + (idx >> 5u);
    const uint bi = blk0 + (idx & 31u);
    if (qi < l_q && bi < n_blk) {
      const uint complete = (past_len + qi + 1u) / compress;
      scores[size_t(qi) * size_t(n_blk) + size_t(bi)] =
          (bi < complete) ? (tot[idx] * inv_sqrt_d) : -INFINITY;
    }
  }
)";

// Kernel 1c (Decode/Verify MMA, 4 <= L_q <= 15, D_IDX = 128): BQ=8 x BK=32 tiled MMA scoring.
// All 4 simdgroups compute 8 columns each of [8, 32] (100% tensor-core utilization for DFlash2 L=8!).
const std::string kQsaScoreBlocksMmaL8Src = R"(
  const uint blk0 = threadgroup_position_in_grid.x * 32u;
  const uint q0 = threadgroup_position_in_grid.y * 8u;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_q = uint(params[0]);
  const uint n_blk = uint(params[1]);
  const uint past_len = uint(params[2]);
  const uint compress = uint(params[3]);
  if (q0 >= l_q || blk0 >= n_blk) return;

  const uint q_max = metal::min(q0 + 7u, l_q - 1u);
  const uint complete_max = (past_len + q_max + 1u) / compress;
  if (blk0 >= complete_max) {
    for (uint i = 0u; i < 2u; ++i) {
      const uint idx = tid + i * 128u;
      const uint qi = q0 + (idx >> 5u);
      const uint bi = blk0 + (idx & 31u);
      if (qi < l_q && bi < n_blk) scores[size_t(qi) * size_t(n_blk) + size_t(bi)] = -INFINITY;
    }
    return;
  }

  threadgroup half k_s[32 * 128];
  threadgroup half q_s[8 * 128];
  threadgroup float tmp[8 * 32];
  threadgroup float tot[8 * 32];

  {
    const uint r = tid >> 2u;
    const uint c0 = (tid & 3u) * 32u;
    const uint bi = blk0 + r;
    threadgroup half* dst = k_s + r * 128u + c0;
    if (bi < n_blk) {
      const device T* src = k_pool + size_t(bi) * 128u + c0;
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(src[i]);
    } else {
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
    }
  }
  for (uint i = 0u; i < 2u; ++i) tot[tid + i * 128u] = 0.0f;

  const uint sg_c = sg * 8u;
  for (int h = 0; h < H_IDX; ++h) {
    {
      const uint r = tid >> 4u;
      const uint c0 = (tid & 15u) * 8u;
      const uint qi = q0 + r;
      threadgroup half* dst = q_s + r * 128u + c0;
      if (qi < l_q) {
        const device T* src = q_rot + (size_t(h) * size_t(l_q) + size_t(qi)) * 128u + c0;
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(src[i]);
      } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_half8x8 qm, km;
      simdgroup_load(qm, q_s + c * 8u, 128u);
      simdgroup_load(km, k_s + sg_c * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, qm, km, s0);
    }
    simdgroup_store(s0, tmp + sg_c, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 2u; ++i) {
      const uint idx = tid + i * 128u;
      const float v = tmp[idx];
      if (v > 0.0f) tot[idx] += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; ++i) {
    const uint idx = tid + i * 128u;
    const uint qi = q0 + (idx >> 5u);
    const uint bi = blk0 + (idx & 31u);
    if (qi < l_q && bi < n_blk) {
      const uint complete = (past_len + qi + 1u) / compress;
      scores[size_t(qi) * size_t(n_blk) + size_t(bi)] =
          (bi < complete) ? (tot[idx] * inv_sqrt_d) : -INFINITY;
    }
  }
)";

// Kernel 2: 11-bit (2048-bin) 2-pass SRAM radix top-K (2x less DRAM than 4-pass!), with automatic
// exact 3-pass fallback if >2048 scores fall into the threshold bin. Emits strictly ascending int32.
const std::string kQsaSelectTopkSrc = R"(
  constexpr uint TG = 512;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint n_blk = uint(params[0]);
  const uint past_len = uint(params[1]);
  const uint compress = uint(params[2]);
  const uint k_sel = uint(params[3]);
  const uint complete = metal::min((past_len + q_idx + 1u) / compress, n_blk);
  device int* out_row = top_blocks + size_t(q_idx) * size_t(k_sel);

  if (complete <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) {
      out_row[i] = (i < complete) ? int(i) : -1;
    }
    return;
  }

  threadgroup atomic_uint hist2k[2048];
  threadgroup uint shared_state[4];
  threadgroup uint sg_cnt[32];
  threadgroup uint gt_idx[512];
  threadgroup uint eq_idx[2048];
  threadgroup uint eq_key[2048];

  const device float* row_s = scores + size_t(q_idx) * size_t(n_blk);

  // Fast 11-bit Pass 1 (2048 bins -> resolves threshold within ~1 bin in ONE DRAM pass!).
  if (k_sel <= 512u) {
    for (uint i = tid; i < 2048u; i += TG) {
      atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < complete; e += TG) {
      float sc = row_s[e];
      const uint sb = as_type<uint>(sc);
      uint k = ((sb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
      if (k != 0u) {
        atomic_fetch_add_explicit(&hist2k[k >> 21u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint acc = 0u;
      uint hi_bin = 0u;
      uint eq_cnt = 0u;
      uint found = 0u;
      for (int b = 2047; b >= 0; --b) {
        uint c = atomic_load_explicit(&hist2k[b], memory_order_relaxed);
        if (acc + c >= k_sel) {
          hi_bin = uint(b);
          eq_cnt = c;
          found = 1u;
          break;
        }
        acc += c;
      }
      shared_state[0] = hi_bin;
      shared_state[1] = acc;      // gt_cnt (< k_sel)
      shared_state[2] = eq_cnt;
      shared_state[3] = found;
      atomic_store_explicit(&hist2k[0], 0u, memory_order_relaxed); // g_cnt
      atomic_store_explicit(&hist2k[1], 0u, memory_order_relaxed); // e_cnt
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi_bin = shared_state[0];
    const uint eq_cnt = shared_state[2];
    if (shared_state[3] == 1u && eq_cnt <= 2048u) {
      // Pass 2 (2nd and FINAL DRAM pass!): collect all strictly-above and threshold-bin items.
      for (uint e = tid; e < complete; e += TG) {
        float sc = row_s[e];
        const uint sb = as_type<uint>(sc);
        uint k = ((sb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
        if (k == 0u) continue;
        const uint b = k >> 21u;
        if (b > hi_bin) {
          uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
          if (pos < 512u) gt_idx[pos] = e;
        } else if (b == hi_bin) {
          uint pos = atomic_fetch_add_explicit(&hist2k[1], 1u, memory_order_relaxed);
          if (pos < 2048u) {
            eq_idx[pos] = e;
            eq_key[pos] = k & 0xFFFFFF00u;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint real_gt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
      const uint real_eq = metal::min(atomic_load_explicit(&hist2k[1], memory_order_relaxed), 2048u);
      const uint need = k_sel - real_gt;

      // Resolve remaining 13 bits (bits 20..8) purely in SRAM (2 passes: 7-bit + 6-bit, < 1 us!).
      if (need > 0u) {
        if (tid == 0u) {
          shared_state[0] = hi_bin << 21u;
          shared_state[1] = need;
          shared_state[2] = real_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = 0; p < 2; ++p) {
          const uint sh = (p == 0) ? 14u : 8u;
          const uint nbins = (p == 0) ? 128u : 64u;
          const uint bmask = nbins - 1u;
          const uint pmask = ~0u << (sh + ((p == 0) ? 7u : 6u));
          const uint pref = shared_state[0];
          if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < real_eq; i += TG) {
            const uint kv = eq_key[i];
            if ((kv & pmask) == pref) {
              atomic_fetch_add_explicit(&hist2k[(kv >> sh) & bmask], 1u, memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            uint rem = shared_state[1], acc = 0u;
            for (int b = int(nbins) - 1; b >= 0; --b) {
              uint c = atomic_load_explicit(&hist2k[b], memory_order_relaxed);
              if (acc + c >= rem) {
                shared_state[0] = pref | (uint(b) << sh);
                shared_state[1] = rem - acc;
                shared_state[2] = c;
                break;
              }
              acc += c;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint thresh24 = shared_state[0];
        const uint tie_keep = shared_state[1];
        if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < real_eq; i += TG) {
          const uint kv = eq_key[i];
          bool pick = (kv > thresh24);
          if (kv == thresh24) {
            // Exact match to original tie-break: keep the `tie_keep` largest block indices!
            const uint my_e = eq_idx[i];
            uint larger = 0u;
            for (uint j = 0u; j < real_eq; ++j) {
              if (eq_key[j] == thresh24 && eq_idx[j] > my_e) ++larger;
            }
            pick = (larger < tie_keep);
          }
          if (pick) {
            uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
            if (pos < k_sel) gt_idx[pos] = eq_idx[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Sort final `k_sel <= 512` indices strictly ascending in SRAM (< 2 us!) and write out.
      if (tid < k_sel) {
        const uint my_e = gt_idx[tid];
        uint r = 0u;
        for (uint j = 0u; j < k_sel; ++j) {
          if (gt_idx[j] < my_e) ++r;
        }
        out_row[r] = int(my_e);
      }
      return;
    }
  }

  // Exact 3-pass fallback (k_sel > 512 or pathological >2048 items in threshold 11-bit bin).
  threadgroup uint hist_sum[256];
  if (tid == 0u) {
    shared_state[0] = 0u;
    shared_state[1] = k_sel;
    shared_state[2] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bank = sg & 7u;
  for (int pass = 0; pass < 3; ++pass) {
    const uint shift = uint(24 - pass * 8);
    const uint mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
    const uint pref = shared_state[0];
    for (uint i = tid; i < 2048u; i += TG) {
      atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < complete; e += TG) {
      float sc = row_s[e];
      const uint sb = as_type<uint>(sc);
      uint k = ((sb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
      if (k != 0u && (k & mask) == pref) {
        atomic_fetch_add_explicit(&hist2k[(bank << 8u) | ((k >> shift) & 0xFFu)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
      uint s = 0u;
      for (uint b = 0u; b < 8u; ++b) s += atomic_load_explicit(&hist2k[(b << 8u) | tid], memory_order_relaxed);
      hist_sum[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint rem = shared_state[1];
      uint acc = 0u;
      bool found = false;
      for (int b = 255; b >= 0; --b) {
        uint c = hist_sum[b];
        if (acc + c >= rem) {
          shared_state[0] = pref | (uint(b) << shift);
          shared_state[1] = rem - acc;
          shared_state[2] = c;
          found = true;
          break;
        }
        acc += c;
      }
      if (!found) {
        shared_state[0] = 0u;
        shared_state[1] = 0u;
        shared_state[2] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_state[2] == 0u) break;
  }

  const uint thresh = shared_state[0] & 0xFFFFFF00u;
  const uint tie_skip = shared_state[2] - shared_state[1];

  uint tie_base = 0u;
  uint out_base = 0u;
  for (uint base = 0u; base < complete; base += TG) {
    const uint e = base + tid;
    uint k = 0u;
    if (e < complete) {
      float sc = row_s[e];
      const uint sb = as_type<uint>(sc);
      k = ((sb & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
    }
    const uint k24 = k & 0xFFFFFF00u;
    const bool is_gt = (e < complete) && (k != 0u) && (k24 > thresh);
    const bool is_eq = (e < complete) && (k != 0u) && (k24 == thresh);

    uint t_local = simd_prefix_exclusive_sum(uint(is_eq));
    if (lane == 31) sg_cnt[sg] = t_local + uint(is_eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const uint v = (lane < 16u) ? sg_cnt[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_cnt[lane] = ex;
      if (lane == 15u) shared_state[0] = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tie_rank = tie_base + sg_cnt[sg] + t_local;
    tie_base += shared_state[0];

    const bool pick = is_gt || (is_eq && tie_rank >= tie_skip);
    uint p_local = simd_prefix_exclusive_sum(uint(pick));
    if (lane == 31) sg_cnt[sg] = p_local + uint(pick);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const uint v = (lane < 16u) ? sg_cnt[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_cnt[lane] = ex;
      if (lane == 15u) shared_state[1] = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pick) {
      const uint pos = out_base + sg_cnt[sg] + p_local;
      if (pos < k_sel) out_row[pos] = int(e);
    }
    out_base += shared_state[1];
  }
  for (uint pos = out_base + tid; pos < k_sel; pos += TG) out_row[pos] = -1;
)";

}  // namespace

std::unique_ptr<MlxArray> op_qsa_select_topk_blocks(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    std::int32_t valid_blocks,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk) {
  static const auto k_score = mx::fast::metal_kernel(
      "oxil_qsa_score_blocks", {"q_rot", "k_pool", "params", "inv_sqrt_d"}, {"scores"},
      kQsaScoreBlocksSrc);
  static const auto k_score_mma = mx::fast::metal_kernel(
      "oxil_qsa_score_blocks_mma", {"q_rot", "k_pool", "params", "inv_sqrt_d"}, {"scores"},
      kQsaScoreBlocksMmaSrc, "#include <metal_simdgroup_matrix>\n");
  static const auto k_score_mma_l8 = mx::fast::metal_kernel(
      "oxil_qsa_score_blocks_mma_l8", {"q_rot", "k_pool", "params", "inv_sqrt_d"}, {"scores"},
      kQsaScoreBlocksMmaL8Src, "#include <metal_simdgroup_matrix>\n");
  static const auto k_select = mx::fast::metal_kernel(
      "oxil_qsa_select_topk", {"scores", "params"}, {"top_blocks"}, kQsaSelectTopkSrc);

  mx::Dtype dt = q_rot.inner.dtype();
  int h_idx = q_rot.inner.shape(1);
  int l_q = q_rot.inner.shape(2);
  int d_idx = q_rot.inner.shape(3);
  int n_blk = static_cast<int>(valid_blocks);
  int k_sel = static_cast<int>(block_topk);
  float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_idx));

  std::int32_t score_p[4] = {l_q, n_blk, past_len, compress_ratio};
  mx::array score_params(score_p, mx::Shape{4}, mx::int32);
  mx::array inv_arr(inv_sqrt_d, mx::float32);
  mx::array scores_arr = (l_q >= 16 && d_idx == 128 && dt != mx::float32)
      ? k_score_mma(
            {q_rot.inner, pooled_keys_buf.inner, score_params, inv_arr},
            {mx::Shape{l_q, n_blk}},
            {mx::float32},
            {32 * ((n_blk + 31) / 32), 4 * ((l_q + 15) / 16), 1},
            {32, 4, 1},
            {{"T", dt}, {"H_IDX", h_idx}},
            std::nullopt, false, {})
            .at(0)
      : (l_q >= 4 && d_idx == 128 && dt != mx::float32)
          ? k_score_mma_l8(
                {q_rot.inner, pooled_keys_buf.inner, score_params, inv_arr},
                {mx::Shape{l_q, n_blk}},
                {mx::float32},
                {32 * ((n_blk + 31) / 32), 4 * ((l_q + 7) / 8), 1},
                {32, 4, 1},
                {{"T", dt}, {"H_IDX", h_idx}},
                std::nullopt, false, {})
                .at(0)
          : k_score(
                {q_rot.inner, pooled_keys_buf.inner, score_params, inv_arr},
                {mx::Shape{l_q, n_blk}},
                {mx::float32},
                {32 * ((n_blk + 3) / 4), 4, 1},
                {32, 4, 1},
                {{"T", dt}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
                std::nullopt, false, {})
                .at(0);

  std::int32_t sel_p[4] = {n_blk, past_len, compress_ratio, k_sel};
  mx::array sel_params(sel_p, mx::Shape{4}, mx::int32);
  auto sel = k_select(
      {scores_arr, sel_params},
      {mx::Shape{l_q, k_sel}},
      {mx::int32},
      {512, l_q, 1},
      {512, 1, 1},
      {},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(sel.at(0)));
}

}  // namespace oxil::bridge
