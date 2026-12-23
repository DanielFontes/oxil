#pragma once

namespace oxil::metal {

// Pure Apple Metal 3.1 + MTLMathModeFast (-ffinite-math-only) zero-readback exact GPU sampling
// (M1–M6, Apple7–Apple11). Uses bitwise IEEE-754 checks and finite sentinel -1e30f (no non-finite
// float intrinsics, coherent device qualifiers, hardware BF16 types, or FP16 subnormal math).
inline const char* kGpuSamplingShaderSource = R"(
#include <metal_stdlib>
using namespace metal;

constant float kNegSentinel = -1e30f, kValidCutoff = -0.5e30f, kValidMin = -1e29f, kValidMax = 1e29f;
constant uint kNoIdx = 0xFFFFFFFFu, kRowSpecVer = 1u, kGlobPenalty = 1u, kGlobMask = 2u, kGlobAnc = 4u;

struct GpuSampleGlobalParams {
  uint R, V, logits_stride, logits_dtype; float output_mult, softcap;
  uint penalty_stride, mask_words_per_row, flags, pad0, pad1, pad2;
};
struct GpuSampleRowDesc {
  float temperature, top_p, min_p; uint top_k;
  float repetition_penalty, frequency_penalty, presence_penalty, u_draw, u_accept;
  uint draft_child_id, row_flags, lane_id, lane_row_first, ancestors_mask, mask_row_idx, pad0, exclude_eos[4];
};
struct GpuSampleShardStats { float max_val, sum_exp; uint admitted_count, best_id; };
struct GpuSampleRowState { uint cut_key, tie_allow, tie_max_id, done; float row_max, inv_temp, total_kept_w; uint pad0; };

inline uint logit_key(float v) { uint b = as_type<uint>(v); if (b == 0x80000000u) b = 0u; return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u); }
inline float key_to_logit(uint k) { return as_type<float>(k ^ ((k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu)); }
inline bool is_bad_f32_bits(uint b) { return ((b & 0x7FFFFFFFu) > 0x7F800000u) || (b == 0xFF800000u); }
inline float clamp_valid(float v) {
  uint b = as_type<uint>(v), mag = b & 0x7FFFFFFFu;
  return (mag > 0x7F800000u) ? kNegSentinel : ((mag == 0x7F800000u) ? ((b & 0x80000000u) ? kValidMin : kValidMax) : min(max(v, kValidMin), kValidMax));
}
inline float safe_exp(float x) { return (x >= 0.0f) ? 1.0f : ((x < -88.0f) ? 0.0f : metal::precise::exp(x)); }
inline float safe_tanh(float x) { return (x >= 18.0f) ? 1.0f : ((x <= -18.0f) ? -1.0f : metal::precise::tanh(x)); }
inline bool is_kept(uint k, uint t, uint ck, uint ta, uint tmid) { return (k > ck) || (k == ck && ta > 0u && t <= tmid); }
inline bool leviathan_accept(bool spec, float drf_w, float res_w, float u_acc) {
  if (!spec) return false;
  float tot = res_w + drf_w, pd = (tot > 0.0f) ? metal::precise::divide(drf_w, tot) : 0.0f;
  return (pd >= 1.0f - 1e-7f) || (res_w <= 0.0f) || (u_acc < pd);
}

inline float load_raw_logit(const device uchar* base, ulong idx, uint dtype, thread bool& bad) {
  bad = false;
  if (dtype == 1u) {
    ushort h = (reinterpret_cast<const device ushort*>(base))[idx];
    uint sign = uint(h & 0x8000u) << 16u, exp = (uint(h) >> 10u) & 0x1Fu, mant = uint(h) & 0x3FFu;
    if (exp == 0x1Fu) { if (mant != 0u || sign != 0u) { bad = true; return kNegSentinel; } return kValidMax; }
    if (exp == 0u) { if (mant == 0u) return 0.0f; float v = float(mant) * 5.9604644775390625e-8f; return (sign != 0u) ? -v : v; }
    return as_type<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
  }
  uint bits = (dtype == 0u) ? (uint((reinterpret_cast<const device ushort*>(base))[idx]) << 16u)
                            : (reinterpret_cast<const device uint*>(base))[idx];
  if (is_bad_f32_bits(bits)) { bad = true; return kNegSentinel; }
  if (bits == 0x7F800000u) return kValidMax;
  float v = as_type<float>(bits); if (v <= kValidCutoff) { bad = true; return kNegSentinel; }
  return clamp_valid(v);
}

// Pass 1: Load BF16/FP16/FP32 logits, apply mult/softcap/EOS/mask/penalties -> private FP32 [R, V].
kernel void oxil_gpu_sample_prep_penalize(
    const device uchar* raw_logits [[buffer(0)]], device float* penalized_logits [[buffer(1)]],
    const device GpuSampleRowDesc* rows [[buffer(2)]], const device uint* penalty_words [[buffer(3)]],
    const device uint* lane_input_tokens [[buffer(4)]], const device uint* constraint_mask [[buffer(5)]],
    constant GpuSampleGlobalParams& gp [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]], uint2 tgp [[threadgroup_position_in_grid]]) {
  const uint tok = gid.x, r = tgp.y; if (tok >= gp.V || r >= gp.R) return;
  const ulong out_idx = ulong(r) * ulong(gp.V) + ulong(tok);
  const GpuSampleRowDesc rd = rows[r];
  if (tok == rd.exclude_eos[0] || tok == rd.exclude_eos[1] ||
      tok == rd.exclude_eos[2] || tok == rd.exclude_eos[3]) { penalized_logits[out_idx] = kNegSentinel; return; }
  if ((gp.flags & kGlobMask) != 0u && rd.mask_row_idx != kNoIdx && gp.mask_words_per_row > 0u) {
    uint mw = constraint_mask[ulong(rd.mask_row_idx) * ulong(gp.mask_words_per_row) + (tok >> 5u)];
    if (((mw >> (tok & 31u)) & 1u) == 0u) { penalized_logits[out_idx] = kNegSentinel; return; }
  }
  bool bad = false;
  float v = load_raw_logit(raw_logits, ulong(r) * ulong(gp.logits_stride) + ulong(tok), gp.logits_dtype, bad);
  if (bad) { penalized_logits[out_idx] = kNegSentinel; return; }
  if (gp.output_mult != 1.0f) v = clamp_valid(v * gp.output_mult);
  if (gp.softcap > 0.0f) v = gp.softcap * safe_tanh(metal::precise::divide(v, gp.softcap));
  const bool has_rep = (rd.repetition_penalty > 0.0f && rd.repetition_penalty != 1.0f);
  const bool has_fp = (rd.frequency_penalty != 0.0f || rd.presence_penalty != 0.0f);
  if (has_rep || has_fp) {
    uint word = ((gp.flags & kGlobPenalty) != 0u && rd.lane_id != kNoIdx && gp.penalty_stride > 0u)
                    ? penalty_words[ulong(rd.lane_id) * ulong(gp.penalty_stride) + ulong(tok)] : 0u;
    uint anc = 0u;
    if ((gp.flags & kGlobAnc) != 0u && rd.ancestors_mask != 0u)
      for (uint m = rd.ancestors_mask; m != 0u; m &= (m - 1u))
        if (lane_input_tokens[rd.lane_row_first + ctz(m)] == tok) anc += 1u;
    const uint total_cnt = (word & 0x7FFFFFFFu) + anc;
    if (has_rep && (total_cnt > 0u || (word & 0x80000000u) != 0u))
      v = clamp_valid(v * ((v > 0.0f) ? metal::precise::divide(1.0f, rd.repetition_penalty) : rd.repetition_penalty));
    if (has_fp && total_cnt > 0u)
      v = clamp_valid(v - (rd.frequency_penalty * float(total_cnt) + rd.presence_penalty));
  }
  penalized_logits[out_idx] = clamp_valid(v);
}

inline void merge_shard(
    thread float& ma, thread float& sa, thread uint& ca, thread uint& ida,
    float mb, float sb, uint cb, uint idb, float inv_t, bool greedy) {
  if (cb == 0u) return;
  if (ca == 0u) { ma = mb; sa = sb; ca = cb; ida = idb; return; }
  ca += cb;
  if (mb > ma) { if (!greedy) sa = sa * safe_exp((ma - mb) * inv_t) + sb; ma = mb; ida = idb; }
  else if (mb == ma) { if (!greedy) sa += sb; if (idb < ida) ida = idb; }
  else if (!greedy) sa += sb * safe_exp((mb - ma) * inv_t);
}

// Pass 2: 16-shard fixed-order online softmax stats (max_val, sum_exp, admitted_count, best_id).
kernel void oxil_gpu_sample_mass_sharded(
    const device float* penalized_logits [[buffer(0)]], const device GpuSampleRowDesc* rows [[buffer(1)]],
    device GpuSampleShardStats* stats [[buffer(2)]], constant GpuSampleGlobalParams& gp [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint2 tgp [[threadgroup_position_in_grid]]) {
  const uint shard = tgp.x, r = tgp.y; if (r >= gp.R || shard >= 16u) return;
  const GpuSampleRowDesc rd = rows[r]; const bool greedy = (rd.temperature <= 1e-5f);
  const float inv_t = greedy ? 1.0f : metal::precise::divide(1.0f, rd.temperature);
  const uint slen = (gp.V + 15u) / 16u, s0 = min(shard * slen, gp.V), s1 = min(s0 + slen, gp.V);
  const device float* row_p = penalized_logits + ulong(r) * ulong(gp.V);
  float m = kNegSentinel, s = 0.0f; uint c = 0u, best = kNoIdx;
  for (uint t = s0 + lid; t < s1; t += 256u) {
    float v = row_p[t]; if (v <= kValidCutoff) continue;
    if (c == 0u) { m = v; s = 1.0f; c = 1u; best = t; }
    else if (v > m) { if (!greedy) s = s * safe_exp((m - v) * inv_t) + 1.0f; m = v; c += 1u; best = t; }
    else if (v == m) { if (!greedy) s += 1.0f; c += 1u; if (t < best) best = t; }
    else { if (!greedy) s += safe_exp((v - m) * inv_t); c += 1u; }
  }
  for (uint off = 16u; off > 0u; off >>= 1u)
    merge_shard(m, s, c, best, simd_shuffle_down(m, off), simd_shuffle_down(s, off),
                simd_shuffle_down(c, off), simd_shuffle_down(best, off), inv_t, greedy);
  threadgroup float tg_m[8], tg_s[8]; threadgroup uint tg_c[8], tg_id[8];
  if ((lid & 31u) == 0u) { uint sg = lid >> 5u; tg_m[sg] = m; tg_s[sg] = s; tg_c[sg] = c; tg_id[sg] = best; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float fm = tg_m[0], fs = tg_s[0]; uint fc = tg_c[0], fid = tg_id[0];
    for (uint i = 1u; i < 8u; ++i) merge_shard(fm, fs, fc, fid, tg_m[i], tg_s[i], tg_c[i], tg_id[i], inv_t, greedy);
    stats[r * 16u + shard] = GpuSampleShardStats{fm, fs, fc, fid};
  }
}

inline uint compute_tie_allow(uint sc, float sw, float tw, float wc, uint avail) {
  if (avail == 0u) return 0u;
  if (wc <= 0.0f) return (sc == 0u) ? 1u : avail;
  float q = metal::precise::divide(max(tw - sw, 0.0f), wc);
  uint est = (q >= float(avail)) ? avail : uint(floor(q));
  while (est > 0u && (sw + float(est - 1u) * wc) >= tw) est -= 1u;
  while (est < avail && (sw + float(est) * wc) < tw) est += 1u;
  return (sc == 0u && est == 0u) ? 1u : est;
}

inline void reduce_16(
    uint lid, bool with_w, thread uint (&c)[16], thread uint (&mn)[16], thread uint (&mx)[16], thread float (&w)[16],
    threadgroup uint* tg_c, threadgroup uint* tg_mn, threadgroup uint* tg_mx, threadgroup float* tg_w) {
  uint sg = lid >> 5u, ln = lid & 31u;
  for (uint b = 0u; b < 16u; ++b) {
    uint sc = simd_sum(c[b]), smn = simd_min(mn[b]), smx = simd_max(mx[b]);
    float sw = with_w ? simd_sum(w[b]) : 0.0f;
    if (ln == 0u) { tg_c[sg * 16u + b] = sc; tg_mn[sg * 16u + b] = smn; tg_mx[sg * 16u + b] = smx; if (with_w) tg_w[sg * 16u + b] = sw; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 16u) {
    uint fc = 0u, fmn = kNoIdx, fmx = 0u; float fw = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { uint i = s * 16u + lid; fc += tg_c[i]; fmn = min(fmn, tg_mn[i]); fmx = max(fmx, tg_mx[i]); if (with_w) fw += tg_w[i]; }
    tg_c[lid] = fc; tg_mn[lid] = fmn; tg_mx[lid] = fmx; if (with_w) tg_w[lid] = fw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline uint find_tie_max_id(
    const device float* row_p, uint V, uint ck, uint ta, uint lid,
    threadgroup uint* tg_c, threadgroup uint* tg_mn, threadgroup uint* tg_mx,
    threadgroup float* tg_w, threadgroup uint* tg_ctrl) {
  uint sh = (V <= 1u) ? 0u : ((31u - clz(V - 1u)) & ~3u), pval = 0u, seen = 0u;
  for (int s = int(sh); s >= 0; s -= 4) {
    uint c[16] = {0}, mn[16], mx[16] = {0}; float dw[16] = {0.0f};
    for (uint b = 0u; b < 16u; ++b) mn[b] = kNoIdx;
    uint hi = pval + ((s >= 28) ? (V - pval) : min(V - pval, 16u << uint(s)));
    for (uint t = pval + lid; t < hi; t += 256u) {
      float v = row_p[t];
      if (v > kValidCutoff && logit_key(v) == ck) { uint n = (t >> uint(s)) & 0xFu; c[n] += 1u; mn[n] = min(mn[n], t); mx[n] = max(mx[n], t); }
    }
    reduce_16(lid, false, c, mn, mx, dw, tg_c, tg_mn, tg_mx, tg_w);
    if (lid == 0u) {
      uint ch = 16u, lne = 0u;
      for (uint b = 0u; b < 16u; ++b) { if (tg_c[b] == 0u) continue; lne = b; if (seen + tg_c[b] >= ta) { ch = b; break; } seen += tg_c[b]; }
      if (ch == 16u) ch = lne;
      tg_ctrl[14] = (tg_mn[ch] == tg_mx[ch]) ? 1u : 0u;
      tg_ctrl[15] = (tg_ctrl[14] != 0u) ? tg_mn[ch] : (pval | (ch << uint(s)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ctrl[14] != 0u) return tg_ctrl[15];
    pval = tg_ctrl[15];
  }
  return pval;
}

inline uint radix_search_key(
    const device float* row_p, uint V, float row_max, float inv_t,
    uint lo_k, uint hi_k, bool by_w, uint tk, float tw, bool scale_tw, bool exit_le256, uint lid,
    threadgroup uint* tg_c, threadgroup uint* tg_mn, threadgroup uint* tg_mx, threadgroup float* tg_w,
    threadgroup uint* tg_ctrl, threadgroup float* tg_fctrl,
    thread uint& ok, thread uint& osc, thread float& osw, thread uint& otc, thread uint& ot_c, thread float& ot_w) {
  if (lo_k >= hi_k) {
    uint lc = 0u;
    for (uint t = lid; t < V; t += 256u) { float v = row_p[t]; if (v > kValidCutoff && logit_key(v) == lo_k) lc += 1u; }
    uint sc = simd_sum(lc); if ((lid & 31u) == 0u) tg_c[lid >> 5u] = sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) { uint tot = 0u; for (uint i = 0u; i < 8u; ++i) tot += tg_c[i]; tg_ctrl[4] = tot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = tg_ctrl[4]; ok = lo_k; osc = 0u; osw = 0.0f; otc = tot; ot_c = tot;
    ot_w = float(tot) * safe_exp((key_to_logit(lo_k) - row_max) * inv_t);
    if (exit_le256 && tot <= 256u) return 2u;
    return (!by_w && (tk == 0u || tk >= tot)) ? ((tk == 0u) ? 2u : 3u) : 1u;
  }
  uint sh = (31u - clz(lo_k ^ hi_k)) & ~3u, pmask = (sh >= 28u) ? 0u : (~0u << (sh + 4u)), pval = lo_k & pmask, sc = 0u;
  float sw = 0.0f, eff_tw = tw; bool first = true;
  while (true) {
    uint c[16], mn[16], mx[16]; float w[16];
    for (uint b = 0u; b < 16u; ++b) { c[b] = 0u; mn[b] = kNoIdx; mx[b] = 0u; w[b] = 0.0f; }
    for (uint t = lid; t < V; t += 256u) {
      float v = row_p[t]; if (v <= kValidCutoff) continue;
      uint k = logit_key(v); if (k < lo_k || k > hi_k || (k & pmask) != pval) continue;
      uint n = (k >> sh) & 0xFu; c[n] += 1u; mn[n] = min(mn[n], k); mx[n] = max(mx[n], k); w[n] += safe_exp((v - row_max) * inv_t);
    }
    reduce_16(lid, true, c, mn, mx, w, tg_c, tg_mn, tg_mx, tg_w);
    if (lid == 0u) {
      uint st = 0u;
      if (first) {
        uint tc = 0u; float tws = 0.0f;
        for (uint b = 0u; b < 16u; ++b) { tc += tg_c[b]; tws += tg_w[b]; }
        tg_ctrl[4] = tc; tg_fctrl[2] = tws;
        if ((exit_le256 && tc <= 256u) || (!by_w && tk == 0u)) st = 2u;
        else if (!by_w && tk >= tc) st = 3u;
        else if (by_w && scale_tw) eff_tw = max(tw, 0.0f) * tws;
      }
      if (st == 0u) {
        uint chosen = 16u, last_ne = 0u, pc = sc; float pw = sw;
        for (int b = 15; b >= 0; --b) {
          uint bc = tg_c[b]; if (bc == 0u) continue;
          float bw = tg_w[b]; last_ne = uint(b); pc = sc; pw = sw;
          if ((!by_w && sc + bc >= tk) || (by_w && sw + bw >= eff_tw)) { chosen = uint(b); break; }
          sc += bc; sw += bw;
        }
        if (chosen == 16u) { chosen = last_ne; sc = pc; sw = pw; }
        if (tg_mn[chosen] == tg_mx[chosen]) {
          st = 1u; tg_ctrl[1] = tg_mn[chosen]; tg_ctrl[2] = sc; tg_ctrl[3] = tg_c[chosen]; tg_fctrl[1] = sw;
        } else {
          uint nsh = (31u - clz(tg_mn[chosen] ^ tg_mx[chosen])) & ~3u, npm = (nsh >= 28u) ? 0u : (~0u << (nsh + 4u));
          tg_ctrl[5] = nsh; tg_ctrl[6] = npm; tg_ctrl[7] = tg_mn[chosen] & npm;
        }
      }
      tg_ctrl[0] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint st = tg_ctrl[0];
    if (st != 0u) { ok = tg_ctrl[1]; osc = tg_ctrl[2]; otc = tg_ctrl[3]; osw = tg_fctrl[1]; ot_c = tg_ctrl[4]; ot_w = tg_fctrl[2]; return st; }
    sh = tg_ctrl[5]; pmask = tg_ctrl[6]; pval = tg_ctrl[7]; first = false;
  }
}

inline void bitonic_sort_256(uint lid, bool id_asc, threadgroup uint* keys, threadgroup uint* ids) {
  for (uint sz = 2u; sz <= 256u; sz <<= 1u)
    for (uint st = sz >> 1u; st > 0u; st >>= 1u) {
      uint p = lid ^ st;
      if (p > lid) {
        uint k0 = keys[lid], i0 = ids[lid], k1 = keys[p], i1 = ids[p];
        bool b10 = id_asc ? (i1 < i0) : ((k1 > k0) || (k1 == k0 && i1 < i0));
        bool b01 = id_asc ? (i0 < i1) : ((k0 > k1) || (k0 == k1 && i0 < i1));
        if (((lid & sz) == 0u) ? b10 : b01) { keys[lid] = k1; ids[lid] = i1; keys[p] = k0; ids[p] = i0; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 3: Merge 16 shards -> greedy fast exit / 16-way pivot search / <=256 TG fast path.
kernel void oxil_gpu_sample_vocab_search(
    const device float* penalized_logits [[buffer(0)]], const device GpuSampleRowDesc* rows [[buffer(1)]],
    const device GpuSampleShardStats* shs [[buffer(2)]], device GpuSampleRowState* row_state [[buffer(3)]],
    device uint* out_tokens [[buffer(4)]], device uint* out_accepted [[buffer(5)]],
    constant GpuSampleGlobalParams& gp [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]], uint2 tgp [[threadgroup_position_in_grid]]) {
  const uint r = tgp.y; if (r >= gp.R) return;
  const GpuSampleRowDesc rd = rows[r]; const bool greedy = (rd.temperature <= 1e-5f);
  const float inv_t = greedy ? 1.0f : metal::precise::divide(1.0f, rd.temperature);
  const bool spec_ver = ((rd.row_flags & kRowSpecVer) != 0u) && (rd.draft_child_id < gp.V);
  threadgroup uint tg_c[128], tg_mn[128], tg_mx[128], tg_ctrl[16], tg_ck[256], tg_ci[256];
  threadgroup float tg_w[128], tg_fctrl[8]; threadgroup atomic_uint tg_cn;
  if (lid == 0u) {
    float fm = kNegSentinel, fs = 0.0f; uint fc = 0u, fid = kNoIdx;
    for (uint s = 0u; s < 16u; ++s) {
      GpuSampleShardStats st = shs[r * 16u + s];
      merge_shard(fm, fs, fc, fid, st.max_val, st.sum_exp, st.admitted_count, st.best_id, inv_t, greedy);
    }
    tg_fctrl[0] = fm; tg_fctrl[3] = fs; tg_ctrl[8] = fc; tg_ctrl[9] = fid;
    if (fc == 0u || greedy || fc == 1u) {
      uint tok = (fc == 0u) ? 0u : fid;
      out_tokens[r] = tok; out_accepted[r] = (spec_ver && rd.draft_child_id == tok) ? 1u : 0u;
      row_state[r] = GpuSampleRowState{(fc == 0u) ? 0u : logit_key(fm), (fc == 0u) ? 0u : 1u, tok, 1u, fm, inv_t, (fc == 0u) ? 0.0f : 1.0f, 0u};
      tg_ctrl[10] = 1u;
    } else tg_ctrl[10] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_ctrl[10] != 0u) return;

  const float row_max = tg_fctrl[0], tot_sum_exp = tg_fctrl[3];
  const uint adm_cnt = tg_ctrl[8], max_key = logit_key(row_max);
  uint min_p_key = (rd.min_p > 0.0f)
      ? min(logit_key(clamp_valid(row_max + rd.temperature * metal::precise::log(min(rd.min_p, 1.0f)))), max_key)
      : logit_key(kValidMin);
  const device float* row_p = penalized_logits + ulong(r) * ulong(gp.V);
  uint cut_key = min_p_key, strict_c = 0u, tie_allow = 1u, tie_tot = 0u, tie_max_id = kNoIdx, final_c = adm_cnt;
  float total_kept_w = tot_sum_exp; bool fast_path = false, apply_tk_tp = false;

  if (rd.min_p <= 0.0f && rd.top_k == 0u && rd.top_p >= 1.0f) {
    fast_path = (adm_cnt <= 256u);
  } else {
    uint k0 = 0u, sc0 = 0u, tc0 = 0u, tot_c = adm_cnt; float sw0 = 0.0f, tot_w = tot_sum_exp;
    bool want_tk = (rd.top_k > 0u), want_tp = (rd.top_p < 1.0f);
    uint st0 = radix_search_key(
        row_p, gp.V, row_max, inv_t, min_p_key, max_key, (!want_tk && want_tp),
        want_tk ? rd.top_k : 0u, (!want_tk && want_tp) ? rd.top_p : 0.0f, (!want_tk && want_tp), true,
        lid, tg_c, tg_mn, tg_mx, tg_w, tg_ctrl, tg_fctrl, k0, sc0, sw0, tc0, tot_c, tot_w);
    if (st0 == 2u && tot_c <= 256u) { fast_path = true; apply_tk_tp = true; }
    else if (!want_tk && !want_tp) { final_c = tot_c; total_kept_w = tot_w; }
    else if (!want_tk && want_tp) {
      float wc = safe_exp((key_to_logit(k0) - row_max) * inv_t);
      cut_key = k0; strict_c = sc0; tie_tot = tc0;
      tie_allow = compute_tie_allow(sc0, sw0, max(rd.top_p, 0.0f) * tot_w, wc, tc0);
      final_c = sc0 + tie_allow; total_kept_w = sw0 + float(tie_allow) * wc; fast_path = (final_c <= 256u);
    } else {
      bool tk_act = (st0 == 1u);
      uint tk_k = tk_act ? k0 : min_p_key, tk_sc = tk_act ? sc0 : 0u, tk_tc = tk_act ? tc0 : 0u;
      uint tk_ta = tk_act ? (rd.top_k - sc0) : 1u, eff_k = tk_act ? rd.top_k : tot_c;
      float tk_sw = tk_act ? sw0 : 0.0f, tk_wc = tk_act ? safe_exp((key_to_logit(tk_k) - row_max) * inv_t) : 0.0f;
      float w_tk = tk_act ? (tk_sw + float(tk_ta) * tk_wc) : tot_w;
      if (eff_k <= 256u || !want_tp) {
        cut_key = tk_k; strict_c = tk_sc; tie_allow = tk_ta; tie_tot = tk_tc; final_c = eff_k; total_kept_w = w_tk;
        if (eff_k <= 256u) { fast_path = true; apply_tk_tp = true; }
      } else {
        float tw = max(rd.top_p, 0.0f) * w_tk, wc = tk_wc, sw_cur = tk_sw; uint avail = tk_ta;
        if (tk_act && (tk_sc == 0u || tk_sw < tw)) { cut_key = tk_k; strict_c = tk_sc; tie_tot = tk_tc; }
        else {
          uint d1 = 0u; float dw1 = 0.0f;
          radix_search_key(row_p, gp.V, row_max, inv_t, tk_act ? (tk_k + 1u) : min_p_key, max_key, true, 0u, tw,
                           false, false, lid, tg_c, tg_mn, tg_mx, tg_w, tg_ctrl, tg_fctrl, cut_key, strict_c, sw_cur, tie_tot, d1, dw1);
          wc = safe_exp((key_to_logit(cut_key) - row_max) * inv_t); avail = tie_tot;
        }
        tie_allow = compute_tie_allow(strict_c, sw_cur, tw, wc, avail);
        final_c = strict_c + tie_allow; total_kept_w = sw_cur + float(tie_allow) * wc; fast_path = (final_c <= 256u);
      }
    }
  }
  if (tie_allow > 0u && tie_allow < tie_tot && (!fast_path || !apply_tk_tp || (strict_c + tie_tot) > 256u))
    tie_max_id = find_tie_max_id(row_p, gp.V, cut_key, tie_allow, lid, tg_c, tg_mn, tg_mx, tg_w, tg_ctrl);
  if (!fast_path) { if (lid == 0u) row_state[r] = GpuSampleRowState{cut_key, tie_allow, tie_max_id, 0u, row_max, inv_t, total_kept_w, 0u}; return; }
  tg_ck[lid] = 0u; tg_ci[lid] = kNoIdx; if (lid == 0u) atomic_store_explicit(&tg_cn, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = lid; t < gp.V; t += 256u) {
    float v = row_p[t]; if (v <= kValidCutoff) continue;
    uint k = logit_key(v);
    if (is_kept(k, t, cut_key, tie_allow, tie_max_id)) { uint pos = atomic_fetch_add_explicit(&tg_cn, 1u, memory_order_relaxed); if (pos < 256u) { tg_ck[pos] = k; tg_ci[pos] = t; } }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_cand = min(atomic_load_explicit(&tg_cn, memory_order_relaxed), 256u);
  if (apply_tk_tp) {
    bitonic_sort_256(lid, false, tg_ck, tg_ci);
    if (lid == 0u) {
      uint keep = (rd.top_k > 0u && rd.top_k < n_cand) ? rd.top_k : n_cand;
      if (rd.top_p < 1.0f && keep > 1u) {
        float wtot = 0.0f, cum = 0.0f; for (uint i = 0u; i < keep; ++i) wtot += safe_exp((key_to_logit(tg_ck[i]) - row_max) * inv_t);
        float tw = max(rd.top_p, 0.0f) * wtot; uint kn = keep;
        for (uint i = 0u; i < keep; ++i) { cum += safe_exp((key_to_logit(tg_ck[i]) - row_max) * inv_t); if (cum >= tw) { kn = i + 1u; break; } }
        keep = max(kn, 1u);
      }
      tg_ctrl[11] = keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n_cand = tg_ctrl[11]; if (lid >= n_cand) { tg_ck[lid] = 0u; tg_ci[lid] = kNoIdx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  bitonic_sort_256(lid, true, tg_ck, tg_ci);
  if (lid == 0u) {
    float res_w = 0.0f, drf_w = 0.0f;
    for (uint i = 0u; i < n_cand; ++i) { float w = safe_exp((key_to_logit(tg_ck[i]) - row_max) * inv_t); if (spec_ver && tg_ci[i] == rd.draft_child_id) drf_w += w; else res_w += w; }
    if (leviathan_accept(spec_ver, drf_w, res_w, rd.u_accept)) { out_tokens[r] = rd.draft_child_id; out_accepted[r] = 1u; }
    else {
      float target = min(max(rd.u_draw, 0.0f), 0.99999994f) * res_w, acc = 0.0f; uint chosen = kNoIdx, last_pos = kNoIdx, last_el = kNoIdx;
      for (uint i = 0u; i < n_cand; ++i) {
        uint id = tg_ci[i]; if (spec_ver && id == rd.draft_child_id) continue;
        last_el = id; float w = safe_exp((key_to_logit(tg_ck[i]) - row_max) * inv_t);
        if (w > 0.0f) { last_pos = id; acc += w; if (acc > target) { chosen = id; break; } }
      }
      out_tokens[r] = (chosen != kNoIdx) ? chosen : ((last_pos != kNoIdx) ? last_pos : ((last_el != kNoIdx) ? last_el : 0u)); out_accepted[r] = 0u;
    }
    row_state[r] = GpuSampleRowState{cut_key, tie_allow, tie_max_id, 1u, row_max, inv_t, res_w + drf_w, 0u};
  }
}

// Pass 4: Divide [0, V) into 64 contiguous token-ID ranges (1/simdgroup), sum residual & draft weight.
kernel void oxil_gpu_sample_draw_ranges(
    const device float* penalized_logits [[buffer(0)]], const device GpuSampleRowDesc* rows [[buffer(1)]],
    const device GpuSampleRowState* states [[buffer(2)]], device float2* range_weights [[buffer(3)]],
    constant GpuSampleGlobalParams& gp [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint2 tgp [[threadgroup_position_in_grid]]) {
  const uint r = tgp.y; if (r >= gp.R) return;
  const GpuSampleRowState rs = states[r]; if (rs.done != 0u) return;
  const uint g = tgp.x * 8u + (lid >> 5u), ln = lid & 31u; if (g >= 64u) return;
  const GpuSampleRowDesc rd = rows[r];
  const bool spec_ver = ((rd.row_flags & kRowSpecVer) != 0u) && (rd.draft_child_id < gp.V);
  const uint rlen = (gp.V + 63u) / 64u, r0 = min(g * rlen, gp.V), r1 = min(r0 + rlen, gp.V);
  const device float* row_p = penalized_logits + ulong(r) * ulong(gp.V);
  float res_w = 0.0f, drf_w = 0.0f;
  for (uint t = r0 + ln; t < r1; t += 32u) {
    float v = row_p[t];
    if (v > kValidCutoff && is_kept(logit_key(v), t, rs.cut_key, rs.tie_allow, rs.tie_max_id)) {
      float w = safe_exp((v - rs.row_max) * rs.inv_temp);
      if (spec_ver && t == rd.draft_child_id) drf_w += w; else res_w += w;
    }
  }
  float sr = simd_sum(res_w), sd = simd_sum(drf_w);
  if (ln == 0u) range_weights[r * 64u + g] = float2(sr, sd);
}

// Pass 5: Reduce 64 ranges -> Leviathan accept -> 1-simdgroup prefix-sum walk in token_id ASC order.
kernel void oxil_gpu_sample_draw_walk(
    const device float* penalized_logits [[buffer(0)]], const device GpuSampleRowDesc* rows [[buffer(1)]],
    const device GpuSampleRowState* states [[buffer(2)]], const device float2* range_weights [[buffer(3)]],
    device uint* out_tokens [[buffer(4)]], device uint* out_accepted [[buffer(5)]],
    constant GpuSampleGlobalParams& gp [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]], uint2 tgp [[threadgroup_position_in_grid]]) {
  const uint r = tgp.y; if (r >= gp.R) return;
  const GpuSampleRowState rs = states[r]; if (rs.done != 0u) return;
  const GpuSampleRowDesc rd = rows[r];
  const bool spec_ver = ((rd.row_flags & kRowSpecVer) != 0u) && (rd.draft_child_id < gp.V);
  threadgroup float tg_rw[64], tg_dw[64], tg_rem; threadgroup uint tg_acc, tg_wg;
  if (lid < 64u) { float2 v = range_weights[r * 64u + lid]; tg_rw[lid] = v.x; tg_dw[lid] = v.y; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    float res_tot = 0.0f, drf_tot = 0.0f;
    for (uint g = 0u; g < 64u; ++g) { res_tot += tg_rw[g]; drf_tot += tg_dw[g]; }
    if (leviathan_accept(spec_ver, drf_tot, res_tot, rd.u_accept)) { out_tokens[r] = rd.draft_child_id; out_accepted[r] = 1u; tg_acc = 1u; }
    else {
      tg_acc = 0u;
      float target = min(max(rd.u_draw, 0.0f), 0.99999994f) * res_tot, cum = 0.0f, rem = 0.0f;
      uint wg = kNoIdx, last_nz = kNoIdx;
      for (uint g = 0u; g < 64u; ++g) {
        float gw = tg_rw[g];
        if (gw > 0.0f) { last_nz = g; if (wg == kNoIdx && (cum + gw) > target) { wg = g; rem = max(target - cum, 0.0f); } cum += gw; }
      }
      tg_wg = (wg != kNoIdx) ? wg : ((last_nz != kNoIdx) ? last_nz : 0u);
      tg_rem = (wg != kNoIdx) ? rem : ((last_nz != kNoIdx) ? 1e30f : -1.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_acc != 0u || lid >= 32u) return;
  const uint rlen = (gp.V + 63u) / 64u, r0 = min(tg_wg * rlen, gp.V), r1 = (tg_rem < 0.0f) ? gp.V : min(r0 + rlen, gp.V);
  const device float* row_p = penalized_logits + ulong(r) * ulong(gp.V);
  float run = 0.0f; uint chosen = kNoIdx, last_pos = kNoIdx, last_el = kNoIdx;
  for (uint base = r0; base < r1; base += 32u) {
    uint t = base + lid; bool el = false; float w = 0.0f;
    if (t < r1) {
      float v = row_p[t];
      if (v > kValidCutoff && is_kept(logit_key(v), t, rs.cut_key, rs.tie_allow, rs.tie_max_id) &&
          !(spec_ver && t == rd.draft_child_id)) { el = true; w = safe_exp((v - rs.row_max) * rs.inv_temp); }
    }
    if (simd_any(el)) { last_el = simd_max(el ? t : 0u); if (tg_rem < 0.0f) { chosen = simd_min(el ? t : kNoIdx); break; } }
    if (simd_any(el && w > 0.0f)) last_pos = simd_max((el && w > 0.0f) ? t : 0u);
    float pref = simd_prefix_inclusive_sum(w), csum = simd_broadcast(pref, 31u);
    if (simd_any(el && (w > 0.0f) && ((run + pref) > tg_rem))) { chosen = simd_min((el && (w > 0.0f) && ((run + pref) > tg_rem)) ? t : kNoIdx); break; }
    run += csum;
  }
  if (lid == 0u) {
    out_tokens[r] = (chosen != kNoIdx) ? chosen : ((last_pos != kNoIdx) ? last_pos : ((last_el != kNoIdx) ? last_el : 0u)); out_accepted[r] = 0u;
  }
}
)";

}  // namespace oxil::metal
