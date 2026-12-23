#pragma once

#include <string>

namespace oxil::metal {

// Bank-Conflict-Free BKV=32 GQA-4 FlashDecoding (`D == 128`, 8.5 KB SRAM, 3 TGs/core):
// - BF16 (`0`), TQ4 sym (`1`), and `q4_gs32_zpf16` asym (`2`)
// - Track C1 Lazy-Ref FP16 `exp2` (`H=6.0f, E_guard=14.5f`, finite sentinel `-1e30f`, 0 subnormals)
// - Unmasked whole-page fast path `[whole_begin, whole_end)` + bit-exact fused `attn_gate` epilogue
// - Direct `univ_flash_attn_gqa_m1` AND 1-dispatch ragged batch `univ_flash_attn_gqa_m1_indirect`!
inline std::string build_univ_attn_decode_m3_source() {
  return R"(
inline void univ_load_kv16_d128_reg(
    const device uint8_t* ptr, uint d_lane, uint kv_mode, uint tq_blk,
    thread half4& r0, thread half4& r1, thread half4& r2, thread half4& r3) {
  if (kv_mode == 0u) {
    const device ushort4* sp = reinterpret_cast<const device ushort4*>(ptr) + d_lane * 4u;
    const ushort4 u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
    r0 = half4(metal::clamp(float4(bf_or_f16_ld(u0.x, false), bf_or_f16_ld(u0.y, false),
                                   bf_or_f16_ld(u0.z, false), bf_or_f16_ld(u0.w, false)), -65504.0f, 65504.0f));
    r1 = half4(metal::clamp(float4(bf_or_f16_ld(u1.x, false), bf_or_f16_ld(u1.y, false),
                                   bf_or_f16_ld(u1.z, false), bf_or_f16_ld(u1.w, false)), -65504.0f, 65504.0f));
    r2 = half4(metal::clamp(float4(bf_or_f16_ld(u2.x, false), bf_or_f16_ld(u2.y, false),
                                   bf_or_f16_ld(u2.z, false), bf_or_f16_ld(u2.w, false)), -65504.0f, 65504.0f));
    r3 = half4(metal::clamp(float4(bf_or_f16_ld(u3.x, false), bf_or_f16_ld(u3.y, false),
                                   bf_or_f16_ld(u3.z, false), bf_or_f16_ld(u3.w, false)), -65504.0f, 65504.0f));
  } else if (kv_mode == 1u) {
    const uint2 wv = reinterpret_cast<const device uint2*>(ptr)[d_lane];
    const half sc = reinterpret_cast<const device half*>(ptr + 64u)[tq_blk];
    unpack_tq4_w4(wv.x, sc, r0, r1);
    unpack_tq4_w4(wv.y, sc, r2, r3);
  } else {
    const uint2 wv = reinterpret_cast<const device uint2*>(ptr)[d_lane];
    const half2 sp = reinterpret_cast<const device half2*>(ptr + 64u)[tq_blk];
    const float sc = float(sp.x), bias = float(sp.y) * sc;
    float4 f0, f1, f2, f3;
    unpack_q4_asym_w4(wv.x, sc, bias, f0, f1);
    unpack_q4_asym_w4(wv.y, sc, bias, f2, f3);
    r0 = half4(metal::clamp(f0, -65504.0f, 65504.0f)); r1 = half4(metal::clamp(f1, -65504.0f, 65504.0f));
    r2 = half4(metal::clamp(f2, -65504.0f, 65504.0f)); r3 = half4(metal::clamp(f3, -65504.0f, 65504.0f));
  }
}

inline void univ_load_q16_d128(
    const device OxilBfT* q_buf, uint tok, uint M, uint n_q, uint kvh, uint gqa, uint h0, uint h,
    uint h_cnt, uint d_lane, float q_scale, uint q_kvh_major,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
  if (h >= h_cnt) { q0 = q1 = q2 = q3 = float4(0.0f); return; }
  const uint gh = h0 + h;
  const size_t q_off = (q_kvh_major != 0u)
      ? (((size_t(kvh) * size_t(M) + size_t(tok)) * size_t(gqa) + size_t(gh)) * 128u)
      : ((size_t(tok) * size_t(n_q) + size_t(kvh * gqa + gh)) * 128u);
  const device ushort4* qp = reinterpret_cast<const device ushort4*>(q_buf + q_off) + d_lane * 4u;
  const ushort4 u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
  q0 = float4(bf_or_f16_ld(u0.x, false), bf_or_f16_ld(u0.y, false), bf_or_f16_ld(u0.z, false), bf_or_f16_ld(u0.w, false)) * q_scale;
  q1 = float4(bf_or_f16_ld(u1.x, false), bf_or_f16_ld(u1.y, false), bf_or_f16_ld(u1.z, false), bf_or_f16_ld(u1.w, false)) * q_scale;
  q2 = float4(bf_or_f16_ld(u2.x, false), bf_or_f16_ld(u2.y, false), bf_or_f16_ld(u2.z, false), bf_or_f16_ld(u2.w, false)) * q_scale;
  q3 = float4(bf_or_f16_ld(u3.x, false), bf_or_f16_ld(u3.y, false), bf_or_f16_ld(u3.z, false), bf_or_f16_ld(u3.w, false)) * q_scale;
}

template <bool WHOLE_PAGE>
inline void univ_gqa_m1_page_step(
    const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint kb, uint k_cnt, uint kv_cap, uint is_sliding, bool pow2_slide, uint kv_mask,
    uint kv_mode, size_t kv_head_bytes, uint ld_kr0, uint ld_dl, uint ld_tqb,
    uint k_sub, uint d_lane, bool my_h_ok,
    float4 q0, float4 q1, float4 q2, float4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& m_ref, thread float& li, threadgroup half* KV_s) {
  constexpr uint KV_STRIDE = 136u;
  constexpr float kDecH = 6.0f, kDecGuard = 14.5f;
  uint slot0 = 0u, slot1 = 0u;
  const bool ok0 = WHOLE_PAGE || (ld_kr0 < k_cnt);
  const bool ok1 = WHOLE_PAGE || (ld_kr0 + 16u < k_cnt);
  if (ok0) {
    const uint kp0 = kb + ld_kr0;
    slot0 = pow2_slide ? (kp0 & kv_mask) : ((is_sliding != 0u) ? (kp0 % kv_cap) : kp0);
    half4 kv0, kv1, kv2, kv3;
    univ_load_kv16_d128_reg(kc_h + size_t(slot0) * kv_head_bytes, ld_dl, kv_mode, ld_tqb, kv0, kv1, kv2, kv3);
    threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_s + ld_kr0 * KV_STRIDE) + ld_dl * 4u;
    kd[0] = kv0; kd[1] = kv1; kd[2] = kv2; kd[3] = kv3;
  }
  if (ok1) {
    const uint kp1 = kb + ld_kr0 + 16u;
    slot1 = pow2_slide ? (kp1 & kv_mask) : ((is_sliding != 0u) ? (kp1 % kv_cap) : kp1);
    half4 kv0, kv1, kv2, kv3;
    univ_load_kv16_d128_reg(kc_h + size_t(slot1) * kv_head_bytes, ld_dl, kv_mode, ld_tqb, kv0, kv1, kv2, kv3);
    threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_s + (ld_kr0 + 16u) * KV_STRIDE) + ld_dl * 4u;
    kd[0] = kv0; kd[1] = kv1; kd[2] = kv2; kd[3] = kv3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float sc[8];
  if (my_h_ok) {
    float t_max = -1e30f;
#pragma unroll
    for (uint g4 = 0u; g4 < 8u; ++g4) {
      const uint kr = g4 * 4u + k_sub;
      float d = -1e30f;
      if (WHOLE_PAGE || (kr < k_cnt)) {
        const threadgroup half4* ks = reinterpret_cast<const threadgroup half4*>(KV_s + kr * KV_STRIDE) + d_lane * 4u;
        d = (dot(q0, float4(ks[0])) + dot(q1, float4(ks[1])))
          + (dot(q2, float4(ks[2])) + dot(q3, float4(ks[3])));
        d += simd_shuffle_xor(d, 4u); d += simd_shuffle_xor(d, 2u); d += simd_shuffle_xor(d, 1u);
        t_max = metal::max(t_max, d);
      }
      sc[g4] = d;
    }
    const bool uninit = (m_ref <= -1e29f);
    if (uninit || simd_any((t_max > -1e29f) && ((t_max - m_ref) > kDecGuard))) {
      const float tile_max = simd_max(t_max);
      if (tile_max > -1e29f) {
        const float new_ref = tile_max - kDecH;
        if (!uninit) {
          const float dm = m_ref - new_ref;
          const float alp = (dm < -126.0f) ? 0.0f : metal::fast::exp2(dm);
          a0 *= alp; a1 *= alp; a2 *= alp; a3 *= alp; li *= alp;
        }
        m_ref = new_ref;
      }
    }
    float ps = 0.0f;
    if (m_ref > -1e29f) {
#pragma unroll
      for (uint g4 = 0u; g4 < 8u; ++g4) {
        const bool ok_g = WHOLE_PAGE || (g4 * 4u + k_sub < k_cnt);
        const float diff = sc[g4] - m_ref;
        const float w = (ok_g && diff >= -14.0f) ? float(metal::fast::exp2(half(diff))) : 0.0f;
        sc[g4] = w; ps += w;
      }
    } else {
#pragma unroll
      for (uint g4 = 0u; g4 < 8u; ++g4) sc[g4] = 0.0f;
    }
    li += simd_sum((d_lane == 0u) ? ps : 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (ok0) {
    half4 vv0, vv1, vv2, vv3;
    univ_load_kv16_d128_reg(vc_h + size_t(slot0) * kv_head_bytes, ld_dl, kv_mode, ld_tqb, vv0, vv1, vv2, vv3);
    threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_s + ld_kr0 * KV_STRIDE) + ld_dl * 4u;
    vd[0] = vv0; vd[1] = vv1; vd[2] = vv2; vd[3] = vv3;
  }
  if (ok1) {
    half4 vv0, vv1, vv2, vv3;
    univ_load_kv16_d128_reg(vc_h + size_t(slot1) * kv_head_bytes, ld_dl, kv_mode, ld_tqb, vv0, vv1, vv2, vv3);
    threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_s + (ld_kr0 + 16u) * KV_STRIDE) + ld_dl * 4u;
    vd[0] = vv0; vd[1] = vv1; vd[2] = vv2; vd[3] = vv3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (my_h_ok) {
#pragma unroll
    for (uint g4 = 0u; g4 < 8u; ++g4) {
      const float w = sc[g4];
      if (w > 0.0f) {
        const uint kr = g4 * 4u + k_sub;
        const threadgroup half4* vs = reinterpret_cast<const threadgroup half4*>(KV_s + kr * KV_STRIDE) + d_lane * 4u;
        a0 = fma(w, float4(vs[0]), a0); a1 = fma(w, float4(vs[1]), a1);
        a2 = fma(w, float4(vs[2]), a2); a3 = fma(w, float4(vs[3]), a3);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void univ_gqa_m1_run_span(
    const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint s_begin, uint s_end, uint kv_cap, uint is_sliding, uint kv_mode, size_t kv_head_bytes,
    uint sg, uint lane, bool my_h_ok, float4 q0, float4 q1, float4 q2, float4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& m_ref, thread float& li, threadgroup half* KV_s) {
  const uint tid = sg * 32u + lane;
  const uint k_sub = lane >> 3u, d_lane = lane & 7u;
  const uint ld_kr0 = tid >> 3u, ld_dl = tid & 7u, ld_tqb = ld_dl >> 1u;
  const bool pow2_slide = (is_sliding != 0u) && ((kv_cap & (kv_cap - 1u)) == 0u);
  const uint kv_mask = kv_cap - 1u;
  const uint whole_end = (s_end > s_begin) ? (s_begin + ((s_end - s_begin) & ~31u)) : s_begin;
  for (uint kb = s_begin; kb < whole_end; kb += 32u) {
    univ_gqa_m1_page_step<true>(kc_h, vc_h, kb, 32u, kv_cap, is_sliding, pow2_slide, kv_mask,
        kv_mode, kv_head_bytes, ld_kr0, ld_dl, ld_tqb, k_sub, d_lane, my_h_ok,
        q0, q1, q2, q3, a0, a1, a2, a3, m_ref, li, KV_s);
  }
  if (whole_end < s_end) {
    univ_gqa_m1_page_step<false>(kc_h, vc_h, whole_end, s_end - whole_end, kv_cap, is_sliding, pow2_slide,
        kv_mask, kv_mode, kv_head_bytes, ld_kr0, ld_dl, ld_tqb, k_sub, d_lane, my_h_ok,
        q0, q1, q2, q3, a0, a1, a2, a3, m_ref, li, KV_s);
  }
  if (!my_h_ok) return;
  a0 += simd_shuffle_xor(a0, 8u); a0 += simd_shuffle_xor(a0, 16u);
  a1 += simd_shuffle_xor(a1, 8u); a1 += simd_shuffle_xor(a1, 16u);
  a2 += simd_shuffle_xor(a2, 8u); a2 += simd_shuffle_xor(a2, 16u);
  a3 += simd_shuffle_xor(a3, 8u); a3 += simd_shuffle_xor(a3, 16u);
}

inline void univ_gqa_m1_store_direct(
    device OxilBfT* direct_out, const device OxilBfT* attn_gate,
    size_t head_off, uint d_lane, uint has_attn_gate,
    float4 a0, float4 a1, float4 a2, float4 a3, float li) {
  const float inv_l = (li > 0.0f) ? (1.0f / li) : 0.0f;
  const float4 o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
  const size_t base = head_off + size_t(d_lane * 16u);
  device OxilBfT* dst = direct_out + base;
  dst[0]  = oxil_attn_out_st(o0.x, attn_gate, base +  0u, has_attn_gate);
  dst[1]  = oxil_attn_out_st(o0.y, attn_gate, base +  1u, has_attn_gate);
  dst[2]  = oxil_attn_out_st(o0.z, attn_gate, base +  2u, has_attn_gate);
  dst[3]  = oxil_attn_out_st(o0.w, attn_gate, base +  3u, has_attn_gate);
  dst[4]  = oxil_attn_out_st(o1.x, attn_gate, base +  4u, has_attn_gate);
  dst[5]  = oxil_attn_out_st(o1.y, attn_gate, base +  5u, has_attn_gate);
  dst[6]  = oxil_attn_out_st(o1.z, attn_gate, base +  6u, has_attn_gate);
  dst[7]  = oxil_attn_out_st(o1.w, attn_gate, base +  7u, has_attn_gate);
  dst[8]  = oxil_attn_out_st(o2.x, attn_gate, base +  8u, has_attn_gate);
  dst[9]  = oxil_attn_out_st(o2.y, attn_gate, base +  9u, has_attn_gate);
  dst[10] = oxil_attn_out_st(o2.z, attn_gate, base + 10u, has_attn_gate);
  dst[11] = oxil_attn_out_st(o2.w, attn_gate, base + 11u, has_attn_gate);
  dst[12] = oxil_attn_out_st(o3.x, attn_gate, base + 12u, has_attn_gate);
  dst[13] = oxil_attn_out_st(o3.y, attn_gate, base + 13u, has_attn_gate);
  dst[14] = oxil_attn_out_st(o3.z, attn_gate, base + 14u, has_attn_gate);
  dst[15] = oxil_attn_out_st(o3.w, attn_gate, base + 15u, has_attn_gate);
}

// Stage 1b: Direct GQA-4 FlashDecoding (`D == 128`, 8.5 KB SRAM).
// Grid: {num_splits, ((gqa + 3) / 4) * n_kv, M}, TG: {128, 1, 1}.
kernel void univ_flash_attn_gqa_m1(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    const device OxilBfT* attn_gate [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr float kLog2E = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
  const uint split_id = tgp.x, tok = tgp.z, gqa = p.n_q / p.n_kv;
  const uint gqa_chunks = (gqa + 3u) >> 2u, kvh = tgp.y / gqa_chunks, h0 = (tgp.y % gqa_chunks) * 4u;
  const uint h_cnt = metal::min(4u, gqa - h0);
  const bool my_h_ok = (sg < h_cnt);
  const uint k_end = p.pos_base + tok + 1u;
  const uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window) ? (k_end - p.sliding_window) : 0u;
  const uint span = k_end - k_start, chunk = (span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = metal::min(k_end, k_start + split_id * chunk);
  const uint s_end = metal::min(k_end, s_begin + chunk);
  const uint k_sub = lane >> 3u, d_lane = lane & 7u;

  float4 q0, q1, q2, q3;
  univ_load_q16_d128(q_buf, tok, p.M, p.n_q, kvh, gqa, h0, sg, h_cnt, d_lane,
                     p.attn_scale * kLog2E, (p.pass_flags & 8u), q0, q1, q2, q3);
  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  float m_ref = -1e30f, li = 0.0f;
  alignas(16) threadgroup half KV_s[32 * 136];
  const size_t kv_hb = size_t(univ_kv_head_bytes(128u, p.kv_mode));
  univ_gqa_m1_run_span(k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_hb,
      v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_hb, s_begin, s_end, p.kv_cap, p.is_sliding,
      p.kv_mode, kv_hb, sg, lane, my_h_ok, q0, q1, q2, q3, a0, a1, a2, a3, m_ref, li, KV_s);
  if (!my_h_ok || k_sub != 0u) return;
  const uint qh = kvh * gqa + h0 + sg;
  if (p.num_splits == 1u) {
    univ_gqa_m1_store_direct(direct_out, attn_gate, (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u,
                             d_lane, p.has_attn_gate, a0, a1, a2, a3, li);
  } else {
    const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
    if (d_lane == 0u) { partial_m[base_idx] = (m_ref <= -1e29f) ? -1e30f : (m_ref * kLn2); partial_l[base_idx] = li; }
    device float4* dst = reinterpret_cast<device float4*>(partial_out + base_idx * 128u) + d_lane * 4u;
    dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
  }
}

// 1-dispatch ragged batch GQA-4 FlashDecoding (`B = 1..32`) driven by `oxil_attn_plan_splits`!
// Grid: plan->split_indirect = {total_splits, ((gqa + 3) / 4) * n_kv, 1}, TG: {128, 1, 1}.
kernel void univ_flash_attn_gqa_m1_indirect(
    const device OxilBfT* q_buf [[buffer(0)]],
    device OxilBfT* direct_out [[buffer(1)]],
    device float* partial_out [[buffer(2)]],
    device float* partial_m [[buffer(3)]],
    device float* partial_l [[buffer(4)]],
    const device OxilAttnLaneDesc* lanes [[buffer(5)]],
    const device OxilAttnSplitsPlan* plan [[buffer(6)]],
    const device OxilBfT* attn_gate [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr float kLog2E = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
  const uint task_id = tgp.x;
  if (task_id >= plan->total_splits) return;
  const uint packed = uint(plan->task_lane_split[task_id]);
  const uint lane_id = packed >> 8u, split_id = packed & 0xFFu;
  const uint num_splits = plan->lane_split_count[lane_id];
  const OxilAttnLaneDesc ld = lanes[lane_id];
  const uint n_q = plan->n_q, n_kv = plan->n_kv, gqa = n_q / n_kv;
  const uint gqa_chunks = (gqa + 3u) >> 2u, kvh = tgp.y / gqa_chunks, h0 = (tgp.y % gqa_chunks) * 4u;
  const uint h_cnt = metal::min(4u, gqa - h0);
  const bool my_h_ok = (sg < h_cnt);
  const uint k_end = ld.kv_len;
  const uint k_start = (ld.sliding_window > 0u && k_end > ld.sliding_window) ? (k_end - ld.sliding_window) : 0u;
  const uint span = (k_end > k_start) ? (k_end - k_start) : 0u;
  const uint chunk = (span + num_splits - 1u) / num_splits;
  const uint s_begin = metal::min(k_end, k_start + split_id * chunk);
  const uint s_end = metal::min(k_end, s_begin + chunk);
  const uint k_sub = lane >> 3u, d_lane = lane & 7u;

  float4 q0, q1, q2, q3;
  univ_load_q16_d128(q_buf, ld.q_row, plan->num_lanes, n_q, kvh, gqa, h0, sg, h_cnt, d_lane,
                     plan->attn_scale * kLog2E, 0u, q0, q1, q2, q3);
  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  float m_ref = -1e30f, li = 0.0f;
  alignas(16) threadgroup half KV_s[32 * 136];
  const size_t kv_hb = size_t(univ_kv_head_bytes(128u, ld.kv_mode));
  univ_gqa_m1_run_span(
      reinterpret_cast<const device uint8_t*>(ld.k_cache_gpu) + size_t(kvh) * size_t(ld.kv_cap) * kv_hb,
      reinterpret_cast<const device uint8_t*>(ld.v_cache_gpu) + size_t(kvh) * size_t(ld.kv_cap) * kv_hb,
      s_begin, s_end, ld.kv_cap, ld.is_sliding, ld.kv_mode, kv_hb, sg, lane, my_h_ok,
      q0, q1, q2, q3, a0, a1, a2, a3, m_ref, li, KV_s);
  if (!my_h_ok || k_sub != 0u) return;
  const uint qh = kvh * gqa + h0 + sg;
  if (num_splits == 1u) {
    univ_gqa_m1_store_direct(direct_out, attn_gate, (size_t(ld.q_row) * size_t(n_q) + size_t(qh)) * 128u,
                             d_lane, plan->has_attn_gate, a0, a1, a2, a3, li);
  } else {
    const size_t base_idx = size_t(task_id) * size_t(n_q) + size_t(qh);
    if (d_lane == 0u) { partial_m[base_idx] = (m_ref <= -1e29f) ? -1e30f : (m_ref * kLn2); partial_l[base_idx] = li; }
    device float4* dst = reinterpret_cast<device float4*>(partial_out + base_idx * 128u) + d_lane * 4u;
    dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
  }
}
)";
}

}  // namespace oxil::metal
