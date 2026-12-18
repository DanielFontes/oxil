#pragma once

namespace oxil::metal::shaders {

// Apple Silicon Metal GPU tail-biting 2-pass beam-search FITQ v1.0 trellis tile encoder.
// Supports all 7 FITQ v1.0 codes (t2..t6) with 1 threadgroup (128 threads) per 16x16 tile:
// - Direct register SyAv evaluation (zero SRAM LUT bank conflicts) + 736 B split_lut for t3p5..t6
// - Local top-2 per thread (256 candidates) + exact 256-element bitonic sort in threadgroup SRAM
// - Exact state deduplication + bidirectional Pass-1 seam anchor + joint (last_free_t..64) closure
// - Exact MSB-first coarse word packing + closed-form optimal planar fine digit packing
static constexpr const char* kFitqEncodeShader = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint SYAV_K[4]  = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
constant uint STEP_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint STEP_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

struct FitqEncodeParams {
  uint n_tiles;
  uint code_id;    // 0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t4, 5=t5, 6=t6
  uint effort_id;  // 0=fast, 1=standard, 2=high
  uint _pad;
};

struct FitqCodeSpec {
  uint ks_c;
  uint win_bits;
  uint win_mask;
  uint m_bits;
  uint state_mask;
  uint n_free;
  uint coarse_words;
  uint tile_words;
  uint fine_bits;
  uint split_sc;
  uint split_delta;
  uint n_coarse;
  bool is_split;
  bool is_q2;
  uint beam_w;
  uint seam_w;
};

inline FitqCodeSpec load_spec(uint code_id, uint effort_id) {
  FitqCodeSpec s;
  s.is_split = (code_id >= 3u);
  s.is_q2 = (code_id == 3u);
  s.win_bits = (code_id == 3u) ? 24u : 32u;
  s.win_mask = (code_id == 3u) ? 0x00FFFFFFu : 0xFFFFFFFFu;
  s.ks_c = (code_id == 1u) ? 10u : ((code_id == 2u) ? 12u : ((code_id == 3u) ? 6u : 8u));
  s.m_bits = s.win_bits - s.ks_c;
  s.state_mask = (1u << s.m_bits) - 1u;
  s.n_free = 1u << s.ks_c;
  s.coarse_words = (code_id == 1u) ? 20u : ((code_id == 2u) ? 24u : ((code_id == 3u) ? 12u : 16u));
  s.fine_bits = (code_id < 3u) ? 0u : ((code_id <= 4u) ? 2u : ((code_id == 5u) ? 3u : 4u));
  s.tile_words = s.coarse_words + (s.fine_bits * 8u);
  s.split_sc = (code_id <= 4u) ? 1u : 4u;
  s.split_delta = (code_id <= 4u) ? 4u : ((code_id == 5u) ? 7u : 3u);
  s.n_coarse = s.is_q2 ? 31u : 46u;

  if (effort_id == 0u) {
    s.beam_w = (code_id == 2u) ? 4u : ((code_id == 1u) ? 8u : 16u);
  } else if (effort_id == 1u) {
    s.beam_w = (code_id == 2u) ? 8u : ((code_id == 1u) ? 16u : 32u);
  } else {
    s.beam_w = (code_id == 2u) ? 16u : 64u;
  }
  s.seam_w = min(s.beam_w * 4u, 128u);
  return s;
}

inline uint decode_coarse_quad(FitqCodeSpec s, uint win, uint phase) {
  if (!s.is_split) {
    uint prod = win * SYAV_K[phase];
    uint masked = prod & 0x87878787u;
    return masked + (masked << 4) + prod;
  }
  uint primary = win * STEP_K0[phase];
  uint q = (primary & 0x0F0F0F0Fu) + ((primary >> 4) & 0x0F0F0F0Fu);
  if (!s.is_q2) {
    uint secondary = win * STEP_K1[phase];
    q += (secondary & 0x0F0F0F0Fu);
  }
  return q;
}

inline float step_cost_direct(
    FitqCodeSpec s,
    uint win,
    uint phase,
    float y0,
    float y1,
    float y2,
    float y3,
    float w) {
  uint q = decode_coarse_quad(s, win, phase);
  uint q0 = q & 0xFFu;
  uint q1 = (q >> 8) & 0xFFu;
  uint q2 = (q >> 16) & 0xFFu;
  uint q3 = (q >> 24) & 0xFFu;
  if (!s.is_split) {
    float d0 = y0 - float(q0);
    float d1 = y1 - float(q1);
    float d2 = y2 - float(q2);
    float d3 = y3 - float(q3);
    return min(w * d0 * d0, 1e12f) + min(w * d1 * d1, 1e12f)
         + min(w * d2 * d2, 1e12f) + min(w * d3 * d3, 1e12f);
  }
  float inv_d = 1.0f / float(s.split_delta);
  float f_max = float((1u << s.fine_bits) - 1u);
  float sc_f = float(s.split_sc);
  float d_f = float(s.split_delta);
  float c0 = sc_f * float(q0);
  float f0 = clamp(round((y0 - c0) * inv_d), 0.0f, f_max);
  float e0 = y0 - (c0 + d_f * f0);
  float c1 = sc_f * float(q1);
  float f1 = clamp(round((y1 - c1) * inv_d), 0.0f, f_max);
  float e1 = y1 - (c1 + d_f * f1);
  float c2 = sc_f * float(q2);
  float f2 = clamp(round((y2 - c2) * inv_d), 0.0f, f_max);
  float e2 = y2 - (c2 + d_f * f2);
  float c3 = sc_f * float(q3);
  float f3 = clamp(round((y3 - c3) * inv_d), 0.0f, f_max);
  float e3 = y3 - (c3 + d_f * f3);
  return min(w * e0 * e0, 1e12f) + min(w * e1 * e1, 1e12f)
       + min(w * e2 * e2, 1e12f) + min(w * e3 * e3, 1e12f);
}

// Full 256-element exact bitonic sort across 128 threads (2 keys/thread) using
// warp-shuffle registers for all j < 32 stages and lockstep dual-half barriers for j >= 32:
// only 11 threadgroup barriers total instead of 37 (3.4x fewer barriers, 0 quality loss).
inline void bitonic_sort_256_warp(ulong a, ulong b, threadgroup ulong* keys, uint tid) {
  for (uint k = 2u; k <= 128u; k <<= 1) {
    bool dir_a = ((tid & k) == 0u);
    bool dir_b = !dir_a;
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      ulong pa, pb;
      if (j < 32u) {
        pa = (ulong(simd_shuffle_xor(uint(a >> 32), j)) << 32)
           | ulong(simd_shuffle_xor(uint(a), j));
        pb = (ulong(simd_shuffle_xor(uint(b >> 32), j)) << 32)
           | ulong(simd_shuffle_xor(uint(b), j));
      } else {
        keys[tid] = a;
        keys[128u + tid] = b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = tid ^ j;
        pa = keys[partner];
        pb = keys[128u + partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      bool low = ((tid & j) == 0u);
      a = (low == dir_a) ? min(a, pa) : max(a, pa);
      b = (low == dir_b) ? min(b, pb) : max(b, pb);
    }
  }
  // Stage k=256, j=128 compare-exchange between ascending `a` and descending `b` (0 barriers!).
  ulong lo = min(a, b);
  ulong hi = max(a, b);
  for (uint j = 64u; j > 0u; j >>= 1) {
    ulong plo, phi;
    if (j < 32u) {
      plo = (ulong(simd_shuffle_xor(uint(lo >> 32), j)) << 32)
          | ulong(simd_shuffle_xor(uint(lo), j));
      phi = (ulong(simd_shuffle_xor(uint(hi >> 32), j)) << 32)
          | ulong(simd_shuffle_xor(uint(hi), j));
    } else {
      keys[tid] = lo;
      keys[128u + tid] = hi;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint partner = tid ^ j;
      plo = keys[partner];
      phi = keys[128u + partner];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool low = ((tid & j) == 0u);
    lo = low ? min(lo, plo) : max(lo, plo);
    hi = low ? min(hi, phi) : max(hi, phi);
  }
  keys[tid] = lo;
  keys[128u + tid] = hi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint MAX_PARENTS>
inline uint expand_step_gpu(
    FitqCodeSpec s,
    uint t,
    uint keep_w,
    uint cur_len,
    uint row_start,
    bool record_parents,
    uint tid,
    device const float* tgts,
    threadgroup const float* w_norm,
    threadgroup uint* cur_states,
    threadgroup float* cur_costs,
    threadgroup uint* next_states,
    threadgroup float* next_costs,
    threadgroup ulong* sort_keys,
    threadgroup float split_lut[4][46],
    threadgroup uchar* parent_idx,
    threadgroup ushort* parent_sym,
    threadgroup uint* out_len_slot) {
  uint phase = t & 3u;
  uint base = t * 4u;
  float y0 = clamp(tgts[base + 0u], -1e6f, 1e6f);
  float y1 = clamp(tgts[base + 1u], -1e6f, 1e6f);
  float y2 = clamp(tgts[base + 2u], -1e6f, 1e6f);
  float y3 = clamp(tgts[base + 3u], -1e6f, 1e6f);
  float w = w_norm[t];

  if (s.is_split) {
    float inv_d = 1.0f / float(s.split_delta);
    float f_max = float((1u << s.fine_bits) - 1u);
    float sc_f = float(s.split_sc);
    float d_f = float(s.split_delta);
    uint total_l = 4u * s.n_coarse;
    for (uint idx = tid; idx < total_l; idx += 128u) {
      uint j = idx / s.n_coarse;
      uint c = idx - j * s.n_coarse;
      float y = (j == 0u) ? y0 : ((j == 1u) ? y1 : ((j == 2u) ? y2 : y3));
      float cb = sc_f * float(c);
      float f = clamp(round((y - cb) * inv_d), 0.0f, f_max);
      float e = y - (cb + d_f * f);
      split_lut[j][c] = min(w * e * e, 1e12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint total_cands = cur_len << s.ks_c;
  uint u_mask = s.n_free - 1u;
  ulong best0 = 0xFFFFFFFFFFFFFFFFul;
  ulong best1 = 0xFFFFFFFFFFFFFFFFul;

  for (uint idx = tid; idx < total_cands; idx += 128u) {
    uint b = idx >> s.ks_c;
    uint u = idx & u_mask;
    uint win = ((cur_states[b] << s.ks_c) | u) & s.win_mask;
    float scost;
    if (!s.is_split) {
      uint prod = win * SYAV_K[phase];
      uint masked = prod & 0x87878787u;
      uint q = masked + (masked << 4) + prod;
      float d0 = y0 - float(q & 0xFFu);
      float d1 = y1 - float((q >> 8) & 0xFFu);
      float d2 = y2 - float((q >> 16) & 0xFFu);
      float d3 = y3 - float((q >> 24) & 0xFFu);
      scost = min(w * d0 * d0, 1e12f) + min(w * d1 * d1, 1e12f)
            + min(w * d2 * d2, 1e12f) + min(w * d3 * d3, 1e12f);
    } else {
      uint primary = win * STEP_K0[phase];
      uint q = (primary & 0x0F0F0F0Fu) + ((primary >> 4) & 0x0F0F0F0Fu);
      if (!s.is_q2) {
        uint secondary = win * STEP_K1[phase];
        q += (secondary & 0x0F0F0F0Fu);
      }
      scost = split_lut[0][q & 0xFFu]
            + split_lut[1][(q >> 8) & 0xFFu]
            + split_lut[2][(q >> 16) & 0xFFu]
            + split_lut[3][(q >> 24) & 0xFFu];
    }
    float total = cur_costs[b] + scost;
    uint total_bits = (total <= 0.0f) ? 0u : (as_type<uint>(min(total, 1e30f)) & 0x7FFFFFFFu);
    ulong key = (ulong(total_bits) << 32) | (ulong(b) << 16) | ulong(u);
    if (key < best0) {
      best1 = best0;
      best0 = key;
    } else if (key < best1) {
      best1 = key;
    }
  }

  bitonic_sort_256_warp(best0, best1, sort_keys, tid);

  // Warp-parallel O(1) state deduplication covering all keep_w <= 128 (4 slots/lane in warp 0).
  if (tid < 32u) {
    uint st0 = 0xFFFFFFFFu;
    uint st1 = 0xFFFFFFFFu;
    uint st2 = 0xFFFFFFFFu;
    uint st3 = 0xFFFFFFFFu;
    uint kept = 0u;
    for (uint i = 0u; i < 256u && kept < keep_w; ++i) {
      ulong key = sort_keys[i];
      if (key == 0xFFFFFFFFFFFFFFFFul) break;
      uint b = uint((key >> 16) & 0xFFFFul);
      uint u = uint(key & 0xFFFFul);
      uint nst = ((cur_states[b] << s.ks_c) | u) & s.state_mask;
      bool dup = ((tid < kept) && (st0 == nst))
              || ((tid + 32u < kept) && (st1 == nst))
              || ((tid + 64u < kept) && (st2 == nst))
              || ((tid + 96u < kept) && (st3 == nst));
      if (!simd_any(dup)) {
        if ((kept & 31u) == tid) {
          uint bank = kept >> 5;
          if (bank == 0u)      st0 = nst;
          else if (bank == 1u) st1 = nst;
          else if (bank == 2u) st2 = nst;
          else                 st3 = nst;
          next_states[kept] = nst;
          next_costs[kept] = as_type<float>(uint(key >> 32));
          if (record_parents && (row_start + kept) < MAX_PARENTS) {
            parent_idx[row_start + kept] = uchar(b);
            parent_sym[row_start + kept] = ushort(u);
          }
        }
        ++kept;
      }
    }
    if (tid == 0u) *out_len_slot = kept;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint new_len = *out_len_slot;
  if (tid < new_len) {
    cur_states[tid] = next_states[tid];
    cur_costs[tid] = next_costs[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return new_len;
}

template <uint MAX_PARENTS>
kernel void oxil_fitq_encode_impl(
    device const float* all_targets [[buffer(0)]],
    device const float* all_weights [[buffer(1)]],
    device uint* all_out [[buffer(2)]],
    constant FitqEncodeParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tg_id >= p.n_tiles) return;

  FitqCodeSpec s = load_spec(p.code_id, p.effort_id);
  device const float* tgts = all_targets + ulong(tg_id) * 256ul;
  device const float* wgts = all_weights + ulong(tg_id) * 64ul;
  device uint* out_w = all_out + ulong(tg_id) * ulong(s.tile_words);

  threadgroup uint cur_states[128];
  threadgroup float cur_costs[128];
  threadgroup uint next_states[128];
  threadgroup float next_costs[128];
  threadgroup ulong sort_keys[256];
  threadgroup float split_lut[4][46];
  threadgroup uchar parent_idx[MAX_PARENTS];
  threadgroup ushort parent_sym[MAX_PARENTS];
  threadgroup ushort step_off[64];
  threadgroup uint seam_states[64];
  threadgroup uchar head_parent[4][64];
  threadgroup float w_norm[64];
  threadgroup ushort syms[64];
  threadgroup uint out_len_slot;
  threadgroup uint anchor_slot;

  // Normalize step weights to [0, 1] via direct division (subnormal-safe, zero -0.0f).
  if (tid < 64u) {
    w_norm[tid] = fabs(wgts[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float max_w = 0.0f;
    for (uint i = 0u; i < 64u; ++i) max_w = max(max_w, w_norm[i]);
    if (max_w > 0.0f) {
      for (uint i = 0u; i < 64u; ++i) {
        w_norm[i] = w_norm[i] / max_w;
      }
    } else {
      for (uint i = 0u; i < 64u; ++i) w_norm[i] = 1.0f;
    }
    cur_states[0] = 0u;
    cur_costs[0] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // PASS 1: Bidirectional seam anchor discovery (steps 52..64 + head steps 0..4).
  uint cur_len = 1u;
  for (uint t = 52u; t < 64u; ++t) {
    cur_len = expand_step_gpu<MAX_PARENTS>(
        s, t, s.beam_w, cur_len, 0u, false, tid, tgts, w_norm,
        cur_states, cur_costs, next_states, next_costs, sort_keys, split_lut,
        parent_idx, parent_sym, &out_len_slot);
  }
  if (tid < cur_len && tid < 64u) {
    seam_states[tid] = cur_states[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint head_len = cur_len;
  for (uint t = 0u; t < 4u; ++t) {
    head_len = expand_step_gpu<MAX_PARENTS>(
        s, t, s.beam_w, head_len, t * 64u, true, tid, tgts, w_norm,
        cur_states, cur_costs, next_states, next_costs, sort_keys, split_lut,
        parent_idx, parent_sym, &out_len_slot);
    if (tid < head_len && tid < 64u) {
      head_parent[t][tid] = parent_idx[t * 64u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    uint idx = 0u;
    for (int t = 3; t >= 0; --t) {
      idx = uint(head_parent[t][idx]);
    }
    uint anc = (idx < 64u) ? (seam_states[idx] & s.state_mask) : 0u;
    anchor_slot = anc;
    cur_states[0] = anc;
    cur_costs[0] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // PASS 2: Tail-biting beam search (0..last_free_t) + joint exact closure (last_free_t..64).
  uint anchor = anchor_slot;
  uint b_c = 64u * s.ks_c;
  uint pin_start = b_c - s.m_bits;
  uint last_free_t = (pin_start - 1u) / s.ks_c;
  cur_len = 1u;
  uint row_cursor = 0u;

  for (uint t = 0u; t < last_free_t; ++t) {
    uint keep_w = (t + 2u >= last_free_t) ? s.seam_w : s.beam_w;
    if (tid == 0u) step_off[t] = ushort(row_cursor);
    cur_len = expand_step_gpu<MAX_PARENTS>(
        s, t, keep_w, cur_len, row_cursor, true, tid, tgts, w_norm,
        cur_states, cur_costs, next_states, next_costs, sort_keys, split_lut,
        parent_idx, parent_sym, &out_len_slot);
    row_cursor += cur_len;
  }

  // Parallel joint closure over ALL (b, hi) at `last_free_t` across all pinned closing steps!
  uint sym_mask = s.n_free - 1u;
  uint last_pin_bits = ((last_free_t + 1u) * s.ks_c > pin_start)
                     ? ((last_free_t + 1u) * s.ks_c - pin_start)
                     : 0u;
  uint last_pin_lo = (last_pin_bits > 0u)
                   ? ((anchor >> (s.m_bits - last_pin_bits)) & ((1u << last_pin_bits) - 1u))
                   : 0u;
  uint free_bits = s.ks_c - last_pin_bits;
  uint last_n_free = 1u << free_bits;
  uint n_pin_steps = 63u - last_free_t;
  uint pinned_syms[4];
  for (uint k = 0u; k < n_pin_steps; ++k) {
    uint tf = last_free_t + 1u + k;
    pinned_syms[k] = (anchor >> (b_c - (tf + 1u) * s.ks_c)) & sym_mask;
  }

  uint total_close = cur_len * last_n_free;
  ulong my_best = 0xFFFFFFFFFFFFFFFFul;
  float best_c_local = 1e35f;
  float y0_0 = clamp(tgts[last_free_t * 4u + 0u], -1e6f, 1e6f);
  float y1_0 = clamp(tgts[last_free_t * 4u + 1u], -1e6f, 1e6f);
  float y2_0 = clamp(tgts[last_free_t * 4u + 2u], -1e6f, 1e6f);
  float y3_0 = clamp(tgts[last_free_t * 4u + 3u], -1e6f, 1e6f);
  float w0 = w_norm[last_free_t];

  for (uint idx = tid; idx < total_close; idx += 128u) {
    uint b = idx >> free_bits;
    uint hi = idx & (last_n_free - 1u);
    float total = cur_costs[b];
    if (total >= best_c_local) continue;
    uint u0 = (hi << last_pin_bits) | last_pin_lo;
    uint win = ((cur_states[b] << s.ks_c) | u0) & s.win_mask;
    total += step_cost_direct(s, win, last_free_t & 3u, y0_0, y1_0, y2_0, y3_0, w0);
    if (total >= best_c_local) continue;
    uint st = win & s.state_mask;
    for (uint k = 0u; k < n_pin_steps; ++k) {
      uint tf = last_free_t + 1u + k;
      uint wf = ((st << s.ks_c) | pinned_syms[k]) & s.win_mask;
      uint bf = tf * 4u;
      total += step_cost_direct(
          s, wf, tf & 3u,
          clamp(tgts[bf + 0u], -1e6f, 1e6f),
          clamp(tgts[bf + 1u], -1e6f, 1e6f),
          clamp(tgts[bf + 2u], -1e6f, 1e6f),
          clamp(tgts[bf + 3u], -1e6f, 1e6f),
          w_norm[tf]);
      if (total >= best_c_local) break;
      st = wf & s.state_mask;
    }
    if (total < best_c_local) {
      float c_pos = min(max(total, 0.0f), 1e30f);
      uint c_bits = (c_pos <= 0.0f) ? 0u : (as_type<uint>(c_pos) & 0x7FFFFFFFu);
      best_c_local = as_type<float>(c_bits);
      my_best = (ulong(c_bits) << 32) | (ulong(b) << 16) | ulong(u0);
    }
  }

  sort_keys[tid] = my_best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      sort_keys[tid] = min(sort_keys[tid], sort_keys[tid + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    ulong win_key = sort_keys[0];
    uint best_b = (win_key == 0xFFFFFFFFFFFFFFFFul) ? 0u : uint((win_key >> 16) & 0xFFFFul);
    uint best_u = (win_key == 0xFFFFFFFFFFFFFFFFul) ? last_pin_lo : uint(win_key & 0xFFFFul);

    syms[last_free_t] = ushort(best_u);
    uint idx = best_b;
    for (int t = int(last_free_t) - 1; t >= 0; --t) {
      uint pos = uint(step_off[t]) + idx;
      syms[t] = parent_sym[pos];
      idx = uint(parent_idx[pos]);
    }
    for (uint k = 0u; k < n_pin_steps; ++k) {
      syms[last_free_t + 1u + k] = ushort(pinned_syms[k]);
    }

    // Pack coarse words MSB-first (exact match with `pack_coarse_syms`).
    for (uint wi = 0u; wi < s.tile_words; ++wi) out_w[wi] = 0u;
    uint bit_pos = 0u;
    for (uint t = 0u; t < 64u; ++t) {
      uint val = uint(syms[t]) & sym_mask;
      uint wi = bit_pos >> 5;
      uint off = bit_pos & 31u;
      uint avail = 32u - off;
      if (s.ks_c <= avail) {
        out_w[wi] |= val << (avail - s.ks_c);
      } else {
        uint spill = s.ks_c - avail;
        out_w[wi] |= val >> spill;
        out_w[wi + 1u] |= val << (32u - spill);
      }
      bit_pos += s.ks_c;
    }

    // For split codes, compute exact closed-form optimal fine digits and pack planar words.
    if (s.is_split) {
      float inv_d = 1.0f / float(s.split_delta);
      float f_max = float((1u << s.fine_bits) - 1u);
      device uint* fine_out = out_w + s.coarse_words;
      uint st = anchor & s.state_mask;
      for (uint t = 0u; t < 64u; ++t) {
        uint win = ((st << s.ks_c) | uint(syms[t])) & s.win_mask;
        uint q = decode_coarse_quad(s, win, t & 3u);
        uint coarse_scaled = s.split_sc * q;
        uint base = t * 4u;
        uint fq = 0u;
        for (uint j = 0u; j < 4u; ++j) {
          float cs = float((coarse_scaled >> (j * 8u)) & 0xFFu);
          float yj = clamp(tgts[base + j], -1e6f, 1e6f);
          uint fj = uint(clamp(round((yj - cs) * inv_d), 0.0f, f_max));
          fq |= fj << (j * 8u);
        }
        if (s.fine_bits == 2u) {
          fine_out[t >> 2] |= (fq & 0x03030303u) << (2u * (t & 3u));
        } else if (s.fine_bits == 4u) {
          fine_out[t >> 1] |= (fq & 0x0F0F0F0Fu) << (4u * (t & 1u));
        } else {
          uint f = fq & 0x07070707u;
          uint g = 3u * (t >> 3);
          uint r = t & 7u;
          if (r == 0u)      fine_out[g] |= f;
          else if (r == 1u) fine_out[g] |= f << 3;
          else if (r == 2u) fine_out[g + 1u] |= f;
          else if (r == 3u) fine_out[g + 1u] |= f << 3;
          else if (r == 4u) fine_out[g + 2u] |= f;
          else if (r == 5u) fine_out[g + 2u] |= f << 3;
          else if (r == 6u) {
            fine_out[g] |= (f & 0x03030303u) << 6;
            fine_out[g + 1u] |= (f & 0x04040404u) << 4;
          } else {
            fine_out[g + 1u] |= (f & 0x01010101u) << 7;
            fine_out[g + 2u] |= (f & 0x06060606u) << 5;
          }
        }
        st = win & s.state_mask;
      }
    }
  }
}

template [[host_name("oxil_fitq_encode_std")]]
kernel void oxil_fitq_encode_impl<2304u>(
    device const float*, device const float*, device uint*,
    constant FitqEncodeParams&, uint, uint);

template [[host_name("oxil_fitq_encode_high")]]
kernel void oxil_fitq_encode_impl<4224u>(
    device const float*, device const float*, device uint*,
    constant FitqEncodeParams&, uint, uint);
)MSL";

}  // namespace oxil::metal::shaders
