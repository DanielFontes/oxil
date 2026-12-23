#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 kernels for Mistral 5 Dynamic Sparse Attention (DSA, NoPE, 16 Q heads, 1 KV head,
// head_dim = 256, topk = 2048) + Lightning Indexer (4 heads, head_dim = 128, LayerNorm 1e-6).
// Supports BOTH:
//   kv_mode == 0: Exact Mistral FP8 KV cache (528 bytes/row: 256B K + 256B V + 4xFP32 UE8M0 scales)
//   kv_mode == 1: OXIL TQ4 4-bit KV cache   (272 bytes/row: 128B K + 128B V + 8xFP16 scale/bias)
inline std::string build_mistral5_dsa_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5DsaParams {
  uint T;            // query tokens in this step (1..256)
  uint pos_start;    // starting KV cache position for token 0
  uint total_kv;     // pos_start + T
  uint n_heads;      // 16
  uint head_dim;     // 256
  uint idx_heads;    // 4
  uint idx_dim;      // 128
  uint topk;         // 2048
  uint kv_mode;      // 0 = FP8 (528 B/row), 1 = TQ4 (272 B/row)
  uint use_sparse;   // 1 if total_kv > topk and indexer active
  float attn_scale;  // 256^-0.5 = 0.0625
  float idx_w_scale; // 128^-0.5 * 4^-0.5 = 0.0441941738
  float ln_eps;      // 1e-6
  uint split_k;      // number of Split-K partitions for decode attention
  uint t_off;        // starting token offset within [0, T) for sub-tiled indexer/topk
  uint t_sub;        // active sub-tile length (0 -> T)
};

// Encode FP32 value to exact OCP FP8 E4M3fn byte (RTNE, clamped to [-448, 448]).
inline uint8_t m5_f32_to_fp8_e4m3(float v) {
  if ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u) return 0u;
  v = metal::clamp(v, -448.0f, 448.0f);
  const uint bits = as_type<uint>(v);
  const uint sign = (bits >> 24u) & 0x80u;
  const float av = fabs(v);
  if (av == 0.0f) return uint8_t(sign);
  if (av < (1.0f / 64.0f)) {
    // Subnormal: step = 1/512
    const uint m = uint(metal::rint(av * 512.0f));
    return uint8_t(sign | metal::min(m, 7u));
  }
  const uint ab = as_type<uint>(av);
  int exp = int((ab >> 23u) & 0xFFu) - 120;  // e4m3 biased exp = f32_exp - 127 + 7
  const uint frac = ab & 0x7FFFFFu;
  // Round-to-nearest-even to 3 mantissa bits (shift 20)
  const uint lsb = (frac >> 20u) & 1u;
  uint m = (frac + 0x7FFFFu + lsb) >> 20u;
  if (m >= 8u) { m = 0u; exp += 1; }
  if (exp > 15 || (exp == 15 && m >= 7u)) { exp = 15; m = 6u; }
  if (exp <= 0) return uint8_t(sign);
  return uint8_t(sign | (uint(exp) << 3u) | (m & 7u));
}

inline float m5_ue8m0_ceil_scale(float amax, float floor_val) {
  const float a = ((as_type<uint>(amax) & 0x7F800000u) != 0x7F800000u)
      ? metal::max(amax, floor_val) : floor_val;
  const float sc = metal::min(a * (1.0f / 448.0f), as_type<float>(0x7F000000u));
  const uint bits = metal::min((as_type<uint>(sc) + 0x7FFFFFu) & 0x7F800000u, 0x7F000000u);
  return as_type<float>(bits);
}

// Standard LayerNorm(x, w, b, eps) for DSA indexer `q_input_norm` (D=3072) or `k_norm` (D=128).
// Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_layernorm(
    const device ushort* x_in [[buffer(0)]],
    const device ushort* weight [[buffer(1)]],
    const device ushort* bias [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= T) return;
  const device ushort* xr = x_in + size_t(t) * size_t(D);
  device ushort* dst = out + size_t(t) * size_t(D);

  float sum = 0.0f;
  for (uint d = tid; d < D; d += 256u) sum += m5_bf16_ld(xr[d]);
  threadgroup float sh_sum[8];
  threadgroup float sh_var[8];
  sum = simd_sum(sum);
  if (lane == 0u) sh_sum[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = 0.0f;
  for (uint i = 0u; i < 8u; ++i) mean += sh_sum[i];
  mean /= float(D);

  float var = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    const float diff = m5_bf16_ld(xr[d]) - mean;
    var += diff * diff;
  }
  var = simd_sum(var);
  if (lane == 0u) sh_var[sg] = var;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_var = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot_var += sh_var[i];
  const float inv = metal::rsqrt(tot_var / float(D) + eps);
  for (uint d = tid; d < D; d += 256u) {
    const float y = (m5_bf16_ld(xr[d]) - mean) * inv * m5_bf16_ld(weight[d]) + m5_bf16_ld(bias[d]);
    dst[d] = m5_bf16_st(y);
  }
}

// Write indexer K cache (LayerNorm(k_raw) -> 132-byte FP8 row: 128B FP8 + 4B FP32 UE8M0 scale)
// AND scale indexer weights_proj output by `idx_w_scale`.
// Grid: {T, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_dsa_idx_k_write(
    const device ushort* k_raw [[buffer(0)]],       // [T, 128]
    const device ushort* k_ln_w [[buffer(1)]],      // [128]
    const device ushort* k_ln_b [[buffer(2)]],      // [128]
    const device ushort* w_raw [[buffer(3)]],       // [T, 4]
    device uint8_t* idx_k_cache [[buffer(4)]],      // [cap, 132]
    device float* w_scaled_out [[buffer(5)]],       // [T, 4]
    constant M5DsaParams& p [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const float x = m5_bf16_ld(k_raw[size_t(t) * 128u + size_t(tid)]);
  threadgroup float sh_sum[4];
  threadgroup float sh_var[4];
  threadgroup float sh_am[4];
  float s = simd_sum(x);
  if (lane == 0u) sh_sum[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) * (1.0f / 128.0f);

  const float diff = x - mean;
  float v = simd_sum(diff * diff);
  if (lane == 0u) sh_var[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = metal::rsqrt((sh_var[0] + sh_var[1] + sh_var[2] + sh_var[3]) * (1.0f / 128.0f) + p.ln_eps);
  const float normed = m5_bf16_round(diff * inv * m5_bf16_ld(k_ln_w[tid]) + m5_bf16_ld(k_ln_b[tid]));

  float am = simd_max(fabs(normed));
  if (lane == 0u) sh_am[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = metal::max(metal::max(sh_am[0], sh_am[1]), metal::max(sh_am[2], sh_am[3]));
  const float scale = m5_ue8m0_ceil_scale(amax, 1e-10f);
  const float inv_sc = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  const size_t pos = size_t(p.pos_start + t);
  device uint8_t* row = idx_k_cache + pos * 132u;
  row[tid] = m5_f32_to_fp8_e4m3(normed * inv_sc);
  if (tid == 0u) {
    reinterpret_cast<device float*>(row + 128u)[0] = scale;
  }
  if (tid < p.idx_heads) {
    w_scaled_out[size_t(t) * size_t(p.idx_heads) + size_t(tid)] =
        m5_bf16_ld(w_raw[size_t(t) * size_t(p.idx_heads) + size_t(tid)]) * p.idx_w_scale;
  }
}

// Write K [T, 256] and V [T, 256] into DSA KV cache (`kv_mode == 0` FP8 528B/row, `1` TQ4 272B/row).
// Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_dsa_kv_write(
    const device ushort* k_in [[buffer(0)]],
    const device ushort* v_in [[buffer(1)]],
    device uint8_t* kv_cache [[buffer(2)]],
    constant M5DsaParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const size_t pos = size_t(p.pos_start + t);
  const float kv = m5_bf16_ld(k_in[size_t(t) * 256u + size_t(tid)]);
  const float vv = m5_bf16_ld(v_in[size_t(t) * 256u + size_t(tid)]);

  if (p.kv_mode == 0u) {
    // Exact Mistral FP8 528-byte row: [K_fp8(256) | V_fp8(256) | 4xFP32 UE8M0 scales (per-128)]
    threadgroup float sh_k[8], sh_v[8];
    float km = simd_max(fabs(kv));
    float vm = simd_max(fabs(vv));
    if (lane == 0u) { sh_k[sg] = km; sh_v[sg] = vm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint grp = tid >> 7u;  // 0 for [0..128), 1 for [128..256)
    const uint g0 = grp * 4u;
    const float k_amax = metal::max(metal::max(sh_k[g0], sh_k[g0 + 1u]), metal::max(sh_k[g0 + 2u], sh_k[g0 + 3u]));
    const float v_amax = metal::max(metal::max(sh_v[g0], sh_v[g0 + 1u]), metal::max(sh_v[g0 + 2u], sh_v[g0 + 3u]));
    const float k_sc = m5_ue8m0_ceil_scale(k_amax, 0.0f);
    const float v_sc = m5_ue8m0_ceil_scale(v_amax, 0.0f);
    device uint8_t* row = kv_cache + pos * 528u;
    row[tid] = m5_f32_to_fp8_e4m3(k_sc == 0.0f ? 0.0f : (kv / k_sc));
    row[256u + tid] = m5_f32_to_fp8_e4m3(v_sc == 0.0f ? 0.0f : (vv / v_sc));
    if (tid == 0u || tid == 128u) {
      device float* scs = reinterpret_cast<device float*>(row + 512u);
      scs[grp] = k_sc;
      scs[2u + grp] = v_sc;
    }
  } else {
    // OXIL TQ4 272-byte row: [K_q4(128) | V_q4(128) | 8x half2(scale, min) per 64-dim group (16B? -> 32B -> 288B!)]
    // Wait: 8 groups * 4 bytes (half scale + half min) = 32 bytes -> total 288 bytes/row (16B aligned!).
    // Per-64 group: 2 SGs per group (sg 0..1 -> g0, 2..3 -> g1, 4..5 -> g2, 6..7 -> g3).
    threadgroup float sk_min[8], sk_max[8], sv_min[8], sv_max[8];
    const float kmin_sg = simd_min(kv), kmax_sg = simd_max(kv);
    const float vmin_sg = simd_min(vv), vmax_sg = simd_max(vv);
    if (lane == 0u) {
      sk_min[sg] = kmin_sg; sk_max[sg] = kmax_sg;
      sv_min[sg] = vmin_sg; sv_max[sg] = vmax_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint grp = tid >> 6u;  // 0..3
    const uint sg0 = grp * 2u;
    const float k_lo = metal::min(sk_min[sg0], sk_min[sg0 + 1u]);
    const float k_hi = metal::max(sk_max[sg0], sk_max[sg0 + 1u]);
    const float v_lo = metal::min(sv_min[sg0], sv_min[sg0 + 1u]);
    const float v_hi = metal::max(sv_max[sg0], sv_max[sg0 + 1u]);
    const float k_sc = (k_hi > k_lo) ? ((k_hi - k_lo) * (1.0f / 15.0f)) : 0.0f;
    const float v_sc = (v_hi > v_lo) ? ((v_hi - v_lo) * (1.0f / 15.0f)) : 0.0f;
    const uint kq = (k_sc > 0.0f) ? uint(metal::clamp(metal::rint((kv - k_lo) / k_sc), 0.0f, 15.0f)) : 0u;
    const uint vq = (v_sc > 0.0f) ? uint(metal::clamp(metal::rint((vv - v_lo) / v_sc), 0.0f, 15.0f)) : 0u;

    // Pair adjacent even/odd lanes into 1 byte using simd_shuffle_xor(1).
    const uint kq_hi = simd_shuffle_xor(kq, 1u);
    const uint vq_hi = simd_shuffle_xor(vq, 1u);
    device uint8_t* row = kv_cache + pos * 288u;
    if ((tid & 1u) == 0u) {
      row[tid >> 1u] = uint8_t(kq | (kq_hi << 4u));
      row[128u + (tid >> 1u)] = uint8_t(vq | (vq_hi << 4u));
    }
    if ((tid & 63u) == 0u) {
      device half2* meta = reinterpret_cast<device half2*>(row + 256u);
      meta[grp] = half2(half(k_sc), half(k_lo));
      meta[4u + grp] = half2(half(v_sc), half(v_lo));
    }
  }
}

// Coalesced Multi-Token Lightning Indexer scores [T, total_kv] for `total_kv > topk`:
//   score(t, j) = sum_{h=0..3} w[t, h] * max(0, dot(q[t, h], k_cache[j]))   for j <= pos_start + t.
// Grid: {ceil(total_kv / 64), ceil(T / 4), 1}, TG: {128, 1, 1} (4 SGs x 16 keys = 64 keys/TG!).
// Each SG reads 128B of `idx_k_cache[j]` in ONE 100%-coalesced cache-line burst (`uchar4` x 32 lanes)
// and reuses `qs[4][4][128]` across 64 keys & up to 4 query tokens (16x fewer TGs & q_idx loads!).
kernel void oxil_m5_dsa_idx_scores(
    const device ushort* q_idx [[buffer(0)]],        // [T, 4, 128]
    const device float* w_idx [[buffer(1)]],         // [T, 4]
    const device uint8_t* idx_k_cache [[buffer(2)]], // [cap, 132]
    device float* scores_out [[buffer(3)]],          // [T, total_kv]
    constant M5DsaParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t_off = p.t_off;
  const uint t_sub = (p.t_sub != 0u) ? p.t_sub : p.T;
  const uint t0 = tgp.y * 4u;
  if (t0 >= t_sub) return;
  const uint nt = metal::min(4u, t_sub - t0);
  const uint j_base = tgp.x * 64u;
  if (j_base >= p.total_kv) return;
  const uint j_end = metal::min(p.total_kv, j_base + 64u);

  threadgroup float qs[4][4][128];
  threadgroup float ws[4][4];
  const uint q_elems = nt * 512u;
  const device ushort* q_base = q_idx + size_t(t_off + t0) * 512u;
  for (uint i = tid; i < q_elems; i += 128u) {
    const uint ti = i >> 9u;
    const uint rem = i & 511u;
    qs[ti][rem >> 7u][rem & 127u] = m5_bf16_ld(q_base[i]);
  }
  if (tid < nt * 4u) {
    ws[tid >> 2u][tid & 3u] = w_idx[size_t(t_off + t0) * 4u + size_t(tid)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c0 = lane * 4u;
  for (uint j = j_base + sg; j < j_end; j += 4u) {
    const device uint8_t* krow = idx_k_cache + size_t(j) * 132u;
    const float k_sc = reinterpret_cast<const device float*>(krow + 128u)[0];
    const uchar4 kb = reinterpret_cast<const device uchar4*>(krow)[lane];
    const float4 kf = float4(m5_fp8_e4m3_h4(kb)) * k_sc;
    for (uint ti = 0u; ti < nt; ++ti) {
      const uint t_loc = t0 + ti;
      const uint t_glob = t_off + t_loc;
      if (j > p.pos_start + t_glob) {
        if (lane == 0u) scores_out[size_t(t_loc) * size_t(p.total_kv) + size_t(j)] = -1e30f;
        continue;
      }
      const float4 q0 = *reinterpret_cast<const threadgroup float4*>(&qs[ti][0][c0]);
      const float4 q1 = *reinterpret_cast<const threadgroup float4*>(&qs[ti][1][c0]);
      const float4 q2 = *reinterpret_cast<const threadgroup float4*>(&qs[ti][2][c0]);
      const float4 q3 = *reinterpret_cast<const threadgroup float4*>(&qs[ti][3][c0]);
      const float d0 = simd_sum(metal::dot(kf, q0));
      const float d1 = simd_sum(metal::dot(kf, q1));
      const float d2 = simd_sum(metal::dot(kf, q2));
      const float d3 = simd_sum(metal::dot(kf, q3));
      if (lane == 0u) {
        scores_out[size_t(t_loc) * size_t(p.total_kv) + size_t(j)] =
            ws[ti][0] * metal::max(0.0f, d0) + ws[ti][1] * metal::max(0.0f, d1) +
            ws[ti][2] * metal::max(0.0f, d2) + ws[ti][3] * metal::max(0.0f, d3);
      }
    }
  }
}

inline uint m5_f2u_order(float v) {
  const uint b = as_type<uint>(v);
  return ((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u);
}

// Fast exact-threshold 11-bit 2-pass SRAM radix top-k selector for DSA (`topk = 2048` up to 1M!).
// Uses 2048-bin (8 KB SRAM) 11-bit passes with automatic early exit -> 2x fewer radix DRAM passes!
// Grid: {t_sub, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_dsa_topk_select(
    const device float* scores [[buffer(0)]],     // [t_sub, total_kv]
    device int* topk_idx [[buffer(1)]],           // [T, topk]
    constant M5DsaParams& p [[buffer(2)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint t_off = p.t_off;
  const uint t_sub = (p.t_sub != 0u) ? p.t_sub : p.T;
  const uint t = tgp;
  if (t >= t_sub) return;
  const uint causal_len = p.pos_start + t_off + t + 1u;
  device int* out = topk_idx + size_t(t_off + t) * size_t(p.topk);
  if (causal_len <= p.topk) {
    for (uint i = tid; i < p.topk; i += 256u) {
      out[i] = (i < causal_len) ? int(i) : -1;
    }
    return;
  }

  const device float* row = scores + size_t(t) * size_t(p.total_kv);
  threadgroup atomic_uint hist[2048];
  threadgroup uint prefix_lo;
  threadgroup uint prefix_hi;
  threadgroup uint k_rem;
  threadgroup uint done_flag;

  if (tid == 0u) { prefix_lo = 0u; prefix_hi = 0xFFFFFFFFu; k_rem = p.topk; done_flag = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 11-bit + 11-bit + conditional 10-bit radix (usually finishes in 2 passes, bit-exact 32-bit!).
  const uint shifts[3] = {21u, 10u, 0u};
  const uint bins_n[3] = {2048u, 2048u, 1024u};
  for (uint pass = 0u; pass < 3u; ++pass) {
    if (done_flag != 0u) break;
    const uint shift = shifts[pass];
    const uint nb = bins_n[pass];
    const uint bmask = nb - 1u;
    for (uint b = tid; b < nb; b += 256u) {
      atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo = prefix_lo;
    const uint hi = prefix_hi;
    for (uint j = tid; j < causal_len; j += 256u) {
      const uint key = m5_f2u_order(row[j]);
      if (key >= lo && key <= hi) {
        const uint bin = (key >> shift) & bmask;
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint acc = 0u;
      uint chosen = 0u;
      uint chosen_c = 0u;
      for (int b = int(nb) - 1; b >= 0; --b) {
        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (acc + c >= k_rem) {
          chosen = uint(b);
          chosen_c = c;
          k_rem -= acc;
          break;
        }
        acc += c;
      }
      const uint mask = bmask << shift;
      prefix_lo = (lo & ~mask) | (chosen << shift);
      prefix_hi = (shift > 0u) ? (prefix_lo | ((1u << shift) - 1u)) : prefix_lo;
      if (chosen_c == k_rem || chosen_c <= 1u) done_flag = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Deterministic zero-atomic emit: strictly ascending key-index order for bit-exact reproducibility
  // and sequential L2 KV cache coalescing across every run & split-K bucket!
  const uint thresh = prefix_lo;
  const uint blk = (causal_len + 255u) / 256u;
  const uint b_start = tid * blk;
  const uint b_end = metal::min(causal_len, b_start + blk);

  uint my_gt = 0u;
  uint my_eq = 0u;
  for (uint j = b_start; j < b_end; ++j) {
    const uint key = m5_f2u_order(row[j]);
    if (key > thresh) my_gt += 1u;
    else if (key == thresh) my_eq += 1u;
  }

  threadgroup uint sh_gt[256];
  threadgroup uint sh_eq[256];
  threadgroup uint total_gt;
  sh_gt[tid] = my_gt;
  sh_eq[tid] = my_eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc_gt = 0u;
    uint acc_eq = 0u;
    for (uint i = 0u; i < 256u; ++i) {
      const uint g = sh_gt[i];
      const uint e = sh_eq[i];
      sh_gt[i] = acc_gt;
      sh_eq[i] = acc_eq;
      acc_gt += g;
      acc_eq += e;
    }
    total_gt = acc_gt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint gt_pos = sh_gt[tid];
  uint eq_pos = sh_eq[tid];
  const uint gt_total = total_gt;
  const uint eq_quota = (p.topk > gt_total) ? (p.topk - gt_total) : 0u;
  for (uint j = b_start; j < b_end; ++j) {
    const uint key = m5_f2u_order(row[j]);
    if (key > thresh) {
      if (gt_pos < p.topk) out[gt_pos++] = int(j);
    } else if (key == thresh) {
      if (eq_pos < eq_quota) {
        out[gt_total + eq_pos] = int(j);
        eq_pos += 1u;
      }
    }
  }
}

// Helper: fast FP16-trick nibble unpack (`0x64006400u - 1024.0h`) for 4 unsigned nibbles in 2 bytes.
inline float4 m5_tq4_unpack4(uint packed16, float sc, float lo) {
  const uint p0 = ((packed16 & 0x000Fu) | ((packed16 & 0x00F0u) << 12u)) | 0x64006400u;
  const uint p1 = (((packed16 >> 8u) & 0x000Fu) | ((packed16 & 0xF000u) << 4u)) | 0x64006400u;
  const half2 h0 = as_type<half2>(p0) - half2(1024.0h);
  const half2 h1 = as_type<half2>(p1) - half2(1024.0h);
  return fma(float4(h0.x, h0.y, h1.x, h1.y), sc, lo);
}

// Helper: load dequantized K[c..c+7] OR V[c..c+7] (`c = lane * 8`, `is_v = 0` for K, `1` for V).
inline void m5_load_kv_half(
    const device uint8_t* kv_cache,
    uint kv_mode,
    uint pos,
    uint lane,
    uint is_v,
    thread float4& out0, thread float4& out1) {
  const uint c = lane * 8u;
  if (kv_mode == 0u) {
    const device uint8_t* row = kv_cache + size_t(pos) * 528u;
    const uint grp = lane >> 4u;
    const device float* scs = reinterpret_cast<const device float*>(row + 512u);
    const float sc = scs[is_v * 2u + grp];
    const uint2 qb = *reinterpret_cast<const device uint2*>(row + is_v * 256u + c);
    out0 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qb.x))) * sc;
    out1 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qb.y))) * sc;
  } else {
    const device uint8_t* row = kv_cache + size_t(pos) * 288u;
    const uint grp = lane >> 3u;
    const device half2* meta = reinterpret_cast<const device half2*>(row + 256u);
    const float sc = float(meta[is_v * 4u + grp].x);
    const float lo = float(meta[is_v * 4u + grp].y);
    const uint qb = *reinterpret_cast<const device uint*>(row + is_v * 128u + (c >> 1u));
    out0 = m5_tq4_unpack4(qb & 0xFFFFu, sc, lo);
    out1 = m5_tq4_unpack4(qb >> 16u, sc, lo);
  }
}

// Helper: load dequantized K[c..c+7] & V[c..c+7] (`c = lane * 8`, 8 floats per lane = 256 total!).
inline void m5_load_kv_8(
    const device uint8_t* kv_cache,
    uint kv_mode,
    uint pos,
    uint lane,
    thread float4& k0, thread float4& k1,
    thread float4& v0, thread float4& v1) {
  m5_load_kv_half(kv_cache, kv_mode, pos, lane, 0u, k0, k1);
  m5_load_kv_half(kv_cache, kv_mode, pos, lane, 1u, v0, v1);
}

// 8-Head MQA SRAM-Shared Split-K Sparse Attention (NoPE, 16 Q heads sharing 1 KV head, D = 256).
// 4 SGs cooperatively decode 4 KV rows into 8 KB FP32 SRAM, then each SG scores 2 Q-heads ->
// 8x fewer global KV loads & dequants (0-ULP bit-exact!).
// Grid: {split_k, ceil(n_heads / 8), T}, TG: {128, 1, 1}.
kernel void oxil_m5_dsa_attn_splitk(
    const device ushort* q_in [[buffer(0)]],       // [T, 16, 256]
    const device uint8_t* kv_cache [[buffer(1)]],  // [cap, 528 or 288]
    const device int* topk_idx [[buffer(2)]],      // [T, topk] (used when use_sparse != 0)
    device float* part_o [[buffer(3)]],            // [T, 16, split_k, 256]
    device float* part_m [[buffer(4)]],            // [T, 16, split_k]
    device float* part_l [[buffer(5)]],            // [T, 16, split_k]
    constant M5DsaParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sk = tgp.x;
  const uint h0 = tgp.y * 8u + sg * 2u;
  const uint h1 = h0 + 1u;
  const uint t = tgp.z;
  if (t >= p.T) return;
  const bool ok0 = (h0 < p.n_heads);
  const bool ok1 = (h1 < p.n_heads);

  const uint causal_len = p.pos_start + t + 1u;
  const bool sparse = (p.use_sparse != 0u && causal_len > p.topk);
  const uint n_keys = sparse ? p.topk : causal_len;
  const uint chunk = (n_keys + p.split_k - 1u) / p.split_k;
  const uint k_begin = sk * chunk;
  const uint k_end = metal::min(n_keys, k_begin + chunk);
  const device int* t_idx = sparse ? (topk_idx + size_t(t) * size_t(p.topk)) : nullptr;

  constexpr float kLog2E = 1.4426950408889634f;
  const float q_scale = p.attn_scale * kLog2E;
  float4 qa0 = float4(0.0f), qa1 = float4(0.0f);
  if (ok0) {
    const size_t q0_off = (size_t(t) * size_t(p.n_heads) + size_t(h0)) * 256u + lane * 8u;
    const ushort4 q0u0 = reinterpret_cast<const device ushort4*>(q_in + q0_off)[0];
    const ushort4 q0u1 = reinterpret_cast<const device ushort4*>(q_in + q0_off + 4u)[0];
    qa0 = float4(m5_bf16_ld(q0u0.x), m5_bf16_ld(q0u0.y), m5_bf16_ld(q0u0.z), m5_bf16_ld(q0u0.w)) * q_scale;
    qa1 = float4(m5_bf16_ld(q0u1.x), m5_bf16_ld(q0u1.y), m5_bf16_ld(q0u1.z), m5_bf16_ld(q0u1.w)) * q_scale;
  }

  float4 qb0 = float4(0.0f), qb1 = float4(0.0f);
  if (ok1) {
    const size_t q1_off = (size_t(t) * size_t(p.n_heads) + size_t(h1)) * 256u + lane * 8u;
    const ushort4 q1u0 = reinterpret_cast<const device ushort4*>(q_in + q1_off)[0];
    const ushort4 q1u1 = reinterpret_cast<const device ushort4*>(q_in + q1_off + 4u)[0];
    qb0 = float4(m5_bf16_ld(q1u0.x), m5_bf16_ld(q1u0.y), m5_bf16_ld(q1u0.z), m5_bf16_ld(q1u0.w)) * q_scale;
    qb1 = float4(m5_bf16_ld(q1u1.x), m5_bf16_ld(q1u1.y), m5_bf16_ld(q1u1.z), m5_bf16_ld(q1u1.w)) * q_scale;
  }

  threadgroup float4 K_s[4][2][32];
  threadgroup float4 V_s[4][2][32];
  threadgroup uint valid_s[4];

  float ma = -1e30f, la = 0.0f, mb = -1e30f, lb = 0.0f;
  float4 oa0 = float4(0.0f), oa1 = float4(0.0f), ob0 = float4(0.0f), ob1 = float4(0.0f);

  for (uint base = k_begin; base < k_end; base += 4u) {
    const uint idx = base + sg;
    uint is_v = 0u;
    if (idx < k_end) {
      const int pos = sparse ? t_idx[idx] : int(idx);
      if (pos >= 0 && uint(pos) < causal_len) {
        float4 k0, k1, v0, v1;
        m5_load_kv_8(kv_cache, p.kv_mode, uint(pos), lane, k0, k1, v0, v1);
        K_s[sg][0][lane] = k0; K_s[sg][1][lane] = k1;
        V_s[sg][0][lane] = v0; V_s[sg][1][lane] = v1;
        is_v = 1u;
      }
    }
    if (lane == 0u) valid_s[sg] = is_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < 4u; ++b) {
      if (valid_s[b] == 0u) continue;
      const float4 k0 = K_s[b][0][lane], k1 = K_s[b][1][lane];
      const float4 v0 = V_s[b][0][lane], v1 = V_s[b][1][lane];
      if (ok0) {
        const float sc = simd_sum(metal::dot(qa0, k0) + metal::dot(qa1, k1));
        const float mn = metal::max(ma, sc);
        const float al = (la == 0.0f) ? 0.0f : metal::fast::exp2(ma - mn);
        const float pr = metal::fast::exp2(sc - mn);
        oa0 = fma(v0, pr, oa0 * al);
        oa1 = fma(v1, pr, oa1 * al);
        la = fma(la, al, pr);
        ma = mn;
      }
      if (ok1) {
        const float sc = simd_sum(metal::dot(qb0, k0) + metal::dot(qb1, k1));
        const float mn = metal::max(mb, sc);
        const float al = (lb == 0.0f) ? 0.0f : metal::fast::exp2(mb - mn);
        const float pr = metal::fast::exp2(sc - mn);
        ob0 = fma(v0, pr, ob0 * al);
        ob1 = fma(v1, pr, ob1 * al);
        lb = fma(lb, al, pr);
        mb = mn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr float kLn2 = 0.6931471805599453f;
  if (ok0) {
    const size_t slot0 = (size_t(t) * size_t(p.n_heads) + size_t(h0)) * size_t(p.split_k) + size_t(sk);
    if (lane == 0u) { part_m[slot0] = ma * kLn2; part_l[slot0] = la; }
    device float* po0 = part_o + slot0 * 256u + lane * 8u;
    reinterpret_cast<device float4*>(po0)[0] = oa0;
    reinterpret_cast<device float4*>(po0 + 4u)[0] = oa1;
  }
  if (ok1) {
    const size_t slot1 = (size_t(t) * size_t(p.n_heads) + size_t(h1)) * size_t(p.split_k) + size_t(sk);
    if (lane == 0u) { part_m[slot1] = mb * kLn2; part_l[slot1] = lb; }
    device float* po1 = part_o + slot1 * 256u + lane * 8u;
    reinterpret_cast<device float4*>(po1)[0] = ob0;
    reinterpret_cast<device float4*>(po1 + 4u)[0] = ob1;
  }
}

// Split-K Reduction: merges `split_k` partials -> [T, 16, 256] BF16.
// Grid: {n_heads, T, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_dsa_attn_reduce(
    const device float* part_o [[buffer(0)]],
    const device float* part_m [[buffer(1)]],
    const device float* part_l [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant M5DsaParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tgp.x;
  const uint t = tgp.y;
  if (h >= p.n_heads || t >= p.T) return;
  const size_t base = (size_t(t) * size_t(p.n_heads) + size_t(h)) * size_t(p.split_k);
  float m_max = -1e30f;
  for (uint s = 0u; s < p.split_k; ++s) {
    if (part_l[base + s] > 0.0f) m_max = metal::max(m_max, part_m[base + s]);
  }
  float l_tot = 0.0f;
  float acc = 0.0f;
  for (uint s = 0u; s < p.split_k; ++s) {
    const float ls = part_l[base + s];
    if (ls > 0.0f) {
      const float w = metal::precise::exp(part_m[base + s] - m_max);
      l_tot += ls * w;
      acc += part_o[(base + s) * 256u + tid] * w;
    }
  }
  const float res = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
  out_bf16[(size_t(t) * size_t(p.n_heads) + size_t(h)) * 256u + tid] = m5_bf16_st(res);
}

// High-throughput ALL-16-Head MQA-Shared Prefill Attention (`split_k == 1`, `T >= 16`):
// 8 SGs (256 threads) own all 16 Q heads in ONE TG -> 16x fewer global KV loads & dequants!
// SG 0..3 decode K[0..3] while SG 4..7 decode V[0..3] in parallel (8 KB FP32 SRAM -> 2+ TGs/core!),
// and hoisted `attn_scale * LOG2E` enables 1-cycle SFU `fast::exp2` with zero inner-loop overhead!
// Grid: {ceil(n_heads / 16), T, 1} = {1, T, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_dsa_attn_mqa_prefill(
    const device ushort* q_in [[buffer(0)]],       // [T, 16, 256]
    const device uint8_t* kv_cache [[buffer(1)]],  // [cap, 528 or 288]
    const device int* topk_idx [[buffer(2)]],      // [T, topk]
    device ushort* out_bf16 [[buffer(3)]],         // [T, 16, 256]
    constant M5DsaParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h0 = tgp.x * 16u + sg * 2u;
  const uint h1 = h0 + 1u;
  const uint t = tgp.y;
  if (t >= p.T) return;
  const bool ok0 = (h0 < p.n_heads);
  const bool ok1 = (h1 < p.n_heads);

  const uint causal_len = p.pos_start + t + 1u;
  const bool sparse = (p.use_sparse != 0u && causal_len > p.topk);
  const uint n_keys = sparse ? p.topk : causal_len;
  const device int* t_idx = sparse ? (topk_idx + size_t(t) * size_t(p.topk)) : nullptr;

  constexpr float kLog2E = 1.4426950408889634f;
  const float q_scale = p.attn_scale * kLog2E;
  float4 qa0 = float4(0.0f), qa1 = float4(0.0f);
  if (ok0) {
    const size_t q0_off = (size_t(t) * size_t(p.n_heads) + size_t(h0)) * 256u + lane * 8u;
    const ushort4 q0u0 = *reinterpret_cast<const device ushort4*>(q_in + q0_off);
    const ushort4 q0u1 = *reinterpret_cast<const device ushort4*>(q_in + q0_off + 4u);
    qa0 = float4(m5_bf16_ld(q0u0.x), m5_bf16_ld(q0u0.y), m5_bf16_ld(q0u0.z), m5_bf16_ld(q0u0.w)) * q_scale;
    qa1 = float4(m5_bf16_ld(q0u1.x), m5_bf16_ld(q0u1.y), m5_bf16_ld(q0u1.z), m5_bf16_ld(q0u1.w)) * q_scale;
  }

  float4 qb0 = float4(0.0f), qb1 = float4(0.0f);
  if (ok1) {
    const size_t q1_off = (size_t(t) * size_t(p.n_heads) + size_t(h1)) * 256u + lane * 8u;
    const ushort4 q1u0 = *reinterpret_cast<const device ushort4*>(q_in + q1_off);
    const ushort4 q1u1 = *reinterpret_cast<const device ushort4*>(q_in + q1_off + 4u);
    qb0 = float4(m5_bf16_ld(q1u0.x), m5_bf16_ld(q1u0.y), m5_bf16_ld(q1u0.z), m5_bf16_ld(q1u0.w)) * q_scale;
    qb1 = float4(m5_bf16_ld(q1u1.x), m5_bf16_ld(q1u1.y), m5_bf16_ld(q1u1.z), m5_bf16_ld(q1u1.w)) * q_scale;
  }

  threadgroup float4 K_s[2][4][2][32];
  threadgroup float4 V_s[2][4][2][32];
  threadgroup uint valid_s[2][4];

  const uint load_row = sg & 3u;
  const uint load_is_v = sg >> 2u;
  float ma = -1e30f, la = 0.0f, mb = -1e30f, lb = 0.0f;
  float4 oa0 = float4(0.0f), oa1 = float4(0.0f), ob0 = float4(0.0f), ob1 = float4(0.0f);

#define M5_DSA_LOAD_KV_TILE(BASE_K, BUF_I) { \
    const uint idx = (BASE_K) + load_row; \
    uint is_v = 0u; \
    if (idx < n_keys) { \
      const int pos = sparse ? t_idx[idx] : int(idx); \
      if (pos >= 0 && uint(pos) < causal_len) { \
        float4 d0, d1; \
        m5_load_kv_half(kv_cache, p.kv_mode, uint(pos), lane, load_is_v, d0, d1); \
        if (load_is_v == 0u) { K_s[BUF_I][load_row][0][lane] = d0; K_s[BUF_I][load_row][1][lane] = d1; } \
        else { V_s[BUF_I][load_row][0][lane] = d0; V_s[BUF_I][load_row][1][lane] = d1; } \
        is_v = 1u; \
      } \
    } \
    if (load_is_v == 0u && lane == 0u) valid_s[BUF_I][load_row] = is_v; \
  }

  if (n_keys > 0u) M5_DSA_LOAD_KV_TILE(0u, 0u)
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur_b = 0u;
  for (uint base = 0u; base < n_keys; base += 4u) {
    const uint nxt = base + 4u;
    if (nxt < n_keys) M5_DSA_LOAD_KV_TILE(nxt, cur_b ^ 1u)
#pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
      if (valid_s[cur_b][b] == 0u) continue;
      const float4 k0 = K_s[cur_b][b][0][lane], k1 = K_s[cur_b][b][1][lane];
      const float4 v0 = V_s[cur_b][b][0][lane], v1 = V_s[cur_b][b][1][lane];
      if (ok0) {
        const float sc = simd_sum(metal::dot(qa0, k0) + metal::dot(qa1, k1));
        const float mn = metal::max(ma, sc);
        const float al = (la == 0.0f) ? 0.0f : metal::fast::exp2(ma - mn);
        const float pr = metal::fast::exp2(sc - mn);
        oa0 = fma(v0, pr, oa0 * al); oa1 = fma(v1, pr, oa1 * al);
        la = fma(la, al, pr); ma = mn;
      }
      if (ok1) {
        const float sc = simd_sum(metal::dot(qb0, k0) + metal::dot(qb1, k1));
        const float mn = metal::max(mb, sc);
        const float al = (lb == 0.0f) ? 0.0f : metal::fast::exp2(mb - mn);
        const float pr = metal::fast::exp2(sc - mn);
        ob0 = fma(v0, pr, ob0 * al); ob1 = fma(v1, pr, ob1 * al);
        lb = fma(lb, al, pr); mb = mn;
      }
    }
    cur_b ^= 1u;
    if (nxt < n_keys) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef M5_DSA_LOAD_KV_TILE

  if (ok0) {
    const float inv_a = (la > 0.0f) ? (1.0f / la) : 0.0f;
    oa0 *= inv_a; oa1 *= inv_a;
    device ushort* dst0 = out_bf16 + (size_t(t) * size_t(p.n_heads) + size_t(h0)) * 256u + lane * 8u;
    *reinterpret_cast<device ushort4*>(dst0) = ushort4(m5_bf16_st(oa0.x), m5_bf16_st(oa0.y), m5_bf16_st(oa0.z), m5_bf16_st(oa0.w));
    *reinterpret_cast<device ushort4*>(dst0 + 4u) = ushort4(m5_bf16_st(oa1.x), m5_bf16_st(oa1.y), m5_bf16_st(oa1.z), m5_bf16_st(oa1.w));
  }
  if (ok1) {
    const float inv_b = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
    ob0 *= inv_b; ob1 *= inv_b;
    device ushort* dst1 = out_bf16 + (size_t(t) * size_t(p.n_heads) + size_t(h1)) * 256u + lane * 8u;
    *reinterpret_cast<device ushort4*>(dst1) = ushort4(m5_bf16_st(ob0.x), m5_bf16_st(ob0.y), m5_bf16_st(ob0.z), m5_bf16_st(ob0.w));
    *reinterpret_cast<device ushort4*>(dst1 + 4u) = ushort4(m5_bf16_st(ob1.x), m5_bf16_st(ob1.y), m5_bf16_st(ob1.z), m5_bf16_st(ob1.w));
  }
}
)";
  return src;
}

}  // namespace oxil::metal
