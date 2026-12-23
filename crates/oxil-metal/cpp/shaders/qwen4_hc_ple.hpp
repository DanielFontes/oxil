#pragma once

#include <string>

namespace oxil::metal {

// Shared activation-dtype preamble for direct Qwen4 shaders:
//  - `act_is_f16 == true`: native FP16 (`half`) on every Apple Silicon M1..M6 (`Swift-Qwen4-4bit`)
//  - `act_is_f16 == false && use_bf16_hw`: native Metal 3.2 `bfloat` on M3/M4/M5/M6
//  - `act_is_f16 == false && !use_bf16_hw`: exact IEEE-RNE BF16 software conversion on M1/M2
inline std::string build_qwen4_act_preamble(bool use_bf16_hw, bool act_is_f16) {
  std::string hdr = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  if (act_is_f16) {
    hdr += R"(
#define OXIL_ACT_F16 1
using OxilActT = half;
inline float act_ld(half v) { return float(v); }
inline half act_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
inline float w16_ld(ushort bits, bool is_f16) {
  return is_f16 ? float(as_type<half>(bits)) : as_type<float>(uint32_t(bits) << 16u);
}
)";
  } else if (use_bf16_hw) {
    hdr += R"(
#define OXIL_ACT_F16 0
using OxilActT = bfloat;
inline float act_ld(bfloat v) { return float(v); }
inline bfloat act_st(float v) { return bfloat(v); }
inline float w16_ld(ushort bits, bool is_f16) {
  return is_f16 ? float(as_type<half>(bits)) : float(as_type<bfloat>(bits));
}
)";
  } else {
    hdr += R"(
#define OXIL_ACT_F16 0
using OxilActT = ushort;
inline float act_ld(ushort v) { return as_type<float>(uint32_t(v) << 16u); }
inline ushort act_st(float v) {
  if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
inline float w16_ld(ushort bits, bool is_f16) {
  return is_f16 ? float(as_type<half>(bits)) : as_type<float>(uint32_t(bits) << 16u);
}
)";
  }
  hdr += R"(
inline float oxil_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
)";
  return hdr;
}

// Clean-room direct Metal shaders for Qwen4 Embedding + Hyper-Connections + PLE + Tap extraction.
inline std::string build_qwen4_hc_ple_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4EmbedParams {
  uint tok_ids[32];
  uint L;
  uint H;
  uint HC;
  uint bits;
  uint gs;
  uint is_f16;
  uint pad0;
  uint pad1;
};

inline uint q4_unpack_elem(const device uint8_t* row, uint k, uint bits) {
  const uint bit_pos = k * bits;
  const uint byte_pos = bit_pos >> 3u;
  const uint shift = bit_pos & 7u;
  const uint mask = (1u << bits) - 1u;
  uint w = uint(row[byte_pos]);
  if (shift + bits > 8u) w |= uint(row[byte_pos + 1u]) << 8u;
  return (w >> shift) & mask;
}

// Lookup `tok_ids[0..L)` and tile across `HC` streams -> `hyper [L, HC * H]`.
// Grid: {1, L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_embed_tile(
    const device uint8_t* w [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device OxilActT* hyper_out [[buffer(3)]],
    constant Q4EmbedParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.L) return;
  const uint tok_id = p.tok_ids[tok];
  const bool f16 = (p.is_f16 != 0u);
  const size_t dst_base = size_t(tok) * size_t(p.HC * p.H);
  if (p.bits == 0u) {
    const device ushort* src = reinterpret_cast<const device ushort*>(w) + size_t(tok_id) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) {
      const OxilActT val = act_st(w16_ld(src[c], f16));
      for (uint s = 0u; s < p.HC; ++s) {
        hyper_out[dst_base + size_t(s) * size_t(p.H) + size_t(c)] = val;
      }
    }
  } else {
    const size_t row_bytes = size_t(p.H) * size_t(p.bits) / 8u;
    const size_t n_groups = size_t(p.H / p.gs);
    const device uint8_t* wr = w + size_t(tok_id) * row_bytes;
    const device ushort* sr = scales + size_t(tok_id) * n_groups;
    const device ushort* br = biases + size_t(tok_id) * n_groups;
    for (uint c = tid; c < p.H; c += 256u) {
      const uint g = c / p.gs;
      const float q = float(q4_unpack_elem(wr, c, p.bits));
      const OxilActT val = act_st(fma(q, w16_ld(sr[g], f16), w16_ld(br[g], f16)));
      for (uint s = 0u; s < p.HC; ++s) {
        hyper_out[dst_base + size_t(s) * size_t(p.H) + size_t(c)] = val;
      }
    }
  }
}

struct Q4HcNormParams {
  uint L;
  uint H;
  uint HC;
  uint norm_groups;
  uint has_pending;
  uint emit_updated;
  float eps;
  uint capture_slot; // < 0xFFFFFFFF: write materialized hyper_out [HC*H] for tok 0 to oracle_out
};

// Optional pending branch inject + per-stream zero-centered RMSNorm (`x * (1 + w)`).
// `emit_updated & 1u`: write updated `hyper_out`; `emit_updated & 2u`: also emit `norm_max_out[tok*8 + s*2 + {0,1}]`.
// Grid: {1, L * HC, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_hc_inject_norm(
    const device OxilActT* hyper_in [[buffer(0)]],
    const device OxilActT* pending_branch [[buffer(1)]],
    const device OxilActT* pending_inj [[buffer(2)]],
    const device OxilActT* hc_norm [[buffer(3)]],
    device OxilActT* hyper_out [[buffer(4)]],
    device OxilActT* normed_out [[buffer(5)]],
    device float* oracle_out [[buffer(6)]],
    device float* norm_max_out [[buffer(7)]],
    constant Q4HcNormParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const uint tok = row / p.HC;
  const uint s = row % p.HC;
  if (tok >= p.L) return;
  const uint g = row % p.norm_groups;
  const size_t pos_base = size_t(row) * size_t(p.H);
  const device OxilActT* hin = hyper_in + pos_base;
  const device OxilActT* wp = hc_norm + size_t(g) * size_t(p.H);
  device OxilActT* hout = hyper_out + pos_base;
  device OxilActT* nout = normed_out + pos_base;

  const float w_inj = (p.has_pending != 0u) ? act_ld(pending_inj[size_t(tok) * size_t(p.HC) + size_t(s)]) : 0.0f;
  const device OxilActT* bp = pending_branch + size_t(tok) * size_t(p.H);
  const bool do_cap = (p.capture_slot != 0xFFFFFFFFu && tok == 0u);
  const bool do_emit_upd = ((p.emit_updated & 1u) != 0u);
  const bool do_emit_max = ((p.emit_updated & 2u) != 0u);
  const size_t cap_base = (size_t(p.capture_slot) * size_t(p.HC) + size_t(s)) * size_t(p.H);

  if (p.H == 2048u) {
    // 256 threads x 8 elems = 2048: keep injected values in 8 explicit scalar regs -> ZERO pass-2 DRAM re-read!
    #define HC_INJ_LD(V, OFF) { \
      const uint _c = tid + (OFF); \
      float _v = act_ld(hin[_c]); \
      if (p.has_pending != 0u) { \
        const float _prod = act_ld(act_st(act_ld(bp[_c]) * w_inj)); \
        const OxilActT _u = act_st(_v + _prod); \
        if (do_emit_upd) hout[_c] = _u; \
        _v = act_ld(_u); \
      } else if (do_emit_upd) { \
        hout[_c] = hin[_c]; \
      } \
      if (do_cap) oracle_out[cap_base + size_t(_c)] = _v; \
      (V) = _v; \
    }
    float v0, v1, v2, v3, v4, v5, v6, v7;
    HC_INJ_LD(v0,    0u); HC_INJ_LD(v1,  256u); HC_INJ_LD(v2,  512u); HC_INJ_LD(v3,  768u);
    HC_INJ_LD(v4, 1024u); HC_INJ_LD(v5, 1280u); HC_INJ_LD(v6, 1536u); HC_INJ_LD(v7, 1792u);
    #undef HC_INJ_LD
    float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3,
               fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    const float inv = metal::rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const OxilActT o0 = act_st(v0 * inv * (1.0f + act_ld(wp[tid +    0u])));
    const OxilActT o1 = act_st(v1 * inv * (1.0f + act_ld(wp[tid +  256u])));
    const OxilActT o2 = act_st(v2 * inv * (1.0f + act_ld(wp[tid +  512u])));
    const OxilActT o3 = act_st(v3 * inv * (1.0f + act_ld(wp[tid +  768u])));
    const OxilActT o4 = act_st(v4 * inv * (1.0f + act_ld(wp[tid + 1024u])));
    const OxilActT o5 = act_st(v5 * inv * (1.0f + act_ld(wp[tid + 1280u])));
    const OxilActT o6 = act_st(v6 * inv * (1.0f + act_ld(wp[tid + 1536u])));
    const OxilActT o7 = act_st(v7 * inv * (1.0f + act_ld(wp[tid + 1792u])));
    nout[tid +    0u] = o0; nout[tid +  256u] = o1; nout[tid +  512u] = o2; nout[tid +  768u] = o3;
    nout[tid + 1024u] = o4; nout[tid + 1280u] = o5; nout[tid + 1536u] = o6; nout[tid + 1792u] = o7;
    if (do_emit_max && p.HC == 4u) {
      const float ml = simd_max(metal::max(metal::max(metal::abs(act_ld(o0)), metal::abs(act_ld(o1))),
                                           metal::max(metal::abs(act_ld(o2)), metal::abs(act_ld(o3)))));
      const float mh = simd_max(metal::max(metal::max(metal::abs(act_ld(o4)), metal::abs(act_ld(o5))),
                                           metal::max(metal::abs(act_ld(o6)), metal::abs(act_ld(o7)))));
      threadgroup float sml[8], smh[8];
      if (lane == 0u) { sml[sg] = ml; smh[sg] = mh; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        const float gl = metal::max(metal::max(metal::max(sml[0], sml[1]), metal::max(sml[2], sml[3])),
                                    metal::max(metal::max(sml[4], sml[5]), metal::max(sml[6], sml[7])));
        const float gh = metal::max(metal::max(metal::max(smh[0], smh[1]), metal::max(smh[2], smh[3])),
                                    metal::max(metal::max(smh[4], smh[5]), metal::max(smh[6], smh[7])));
        norm_max_out[size_t(tok) * 8u + size_t(s) * 2u + 0u] = gl;
        norm_max_out[size_t(tok) * 8u + size_t(s) * 2u + 1u] = gh;
      }
    }
    return;
  }

  float ss = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    float v = act_ld(hin[c]);
    if (p.has_pending != 0u) {
      const float prod = act_ld(act_st(act_ld(bp[c]) * w_inj));
      const OxilActT u = act_st(v + prod);
      if (do_emit_upd) hout[c] = u;
      v = act_ld(u);
    } else if (do_emit_upd) {
      hout[c] = hin[c];
    }
    if (do_cap) oracle_out[cap_base + size_t(c)] = v;
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  const float inv = metal::rsqrt(tot / float(p.H) + p.eps);

  for (uint c = tid; c < p.H; c += 256u) {
    float v;
    if (do_emit_upd) {
      v = act_ld(hout[c]);
    } else if (p.has_pending != 0u) {
      const float prod = act_ld(act_st(act_ld(bp[c]) * w_inj));
      v = act_ld(act_st(act_ld(hin[c]) + prod));
    } else {
      v = act_ld(hin[c]);
    }
    nout[c] = act_st(v * inv * (1.0f + act_ld(wp[c])));
  }
}

// Pure branch inject without RMSNorm (used before PLE on layer 1 or final layer tail).
// Grid: {ceil(HC*H/256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_hc_inject_only(
    const device OxilActT* hyper_in [[buffer(0)]],
    const device OxilActT* branch [[buffer(1)]],
    const device OxilActT* inj [[buffer(2)]],
    device OxilActT* hyper_out [[buffer(3)]],
    device float* oracle_out [[buffer(4)]],
    constant Q4HcNormParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint idx = tgp.x * 256u + tid;
  const uint total = p.HC * p.H;
  if (tok >= p.L || idx >= total) return;
  const uint s = idx / p.H;
  const uint c = idx % p.H;
  const float w = act_ld(inj[size_t(tok) * size_t(p.HC) + size_t(s)]);
  const float b = act_ld(branch[size_t(tok) * size_t(p.H) + size_t(c)]);
  const float prod = act_ld(act_st(b * w));
  const size_t pos = size_t(tok) * size_t(total) + size_t(idx);
  const OxilActT u = act_st(act_ld(hyper_in[pos]) + prod);
  hyper_out[pos] = u;
  if (p.capture_slot != 0xFFFFFFFFu && tok == 0u) {
    oracle_out[size_t(p.capture_slot) * size_t(total) + size_t(idx)] = act_ld(u);
  }
}

struct Q4HcDownParams {
  uint L;
  uint down_dim;
  uint HC;
  uint has_inject;
};

// Splits `raw [L, down_dim + (has_inject ? HC : 0)]` -> `mix = silu(raw/HC)` + `inj = 2*sigmoid(raw/HC)`.
// Grid: {ceil((down_dim + HC) / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_hc_down_silu_inject(
    const device OxilActT* raw [[buffer(0)]],
    device OxilActT* mix_out [[buffer(1)]],
    device OxilActT* inj_out [[buffer(2)]],
    constant Q4HcDownParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint idx = tgp.x * 256u + tid;
  const uint stride = p.down_dim + (p.has_inject != 0u ? p.HC : 0u);
  if (tok >= p.L || idx >= stride) return;
  const float inv_hc = act_ld(act_st(1.0f / float(p.HC)));
  const float v = act_ld(act_st(act_ld(raw[size_t(tok) * size_t(stride) + size_t(idx)]) * inv_hc));
  const float sig = act_ld(act_st(oxil_sigmoid(v)));
  if (idx < p.down_dim) {
    mix_out[size_t(tok) * size_t(p.down_dim) + size_t(idx)] = act_st(v * sig);
  } else {
    inj_out[size_t(tok) * size_t(p.HC) + size_t(idx - p.down_dim)] = act_st(2.0f * sig);
  }
}

struct Q4HcMixParams {
  uint L;
  uint H;
  uint HC;
  int tap_slot;      // < 0: disabled, >= 0: write tap into `taps_out`
  uint total_taps;
  uint tap_mode;     // 0: PostNextHcMix (write mixed), 1: MeanStreams (mean over hyper)
  uint pad0;
  uint pad1;
};

// Combines `up [L, HC*H]` & `normed [L, HC*H]` -> `mixed [L, H]` + optional DFlash2 tap!
// Grid: {ceil(H / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_hc_mix_streams(
    const device OxilActT* up [[buffer(0)]],
    const device OxilActT* normed [[buffer(1)]],
    const device OxilActT* hyper [[buffer(2)]],
    device OxilActT* mixed_out [[buffer(3)]],
    device OxilActT* taps_out [[buffer(4)]],
    constant Q4HcMixParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (tok >= p.L || c >= p.H) return;
  const size_t base = size_t(tok) * size_t(p.HC * p.H) + size_t(c);
  float acc = 0.0f;
  for (uint s = 0u; s < p.HC; ++s) {
    const size_t idx = base + size_t(s) * size_t(p.H);
    const float u = act_ld(up[idx]);
    const float sig = act_ld(act_st(oxil_sigmoid(u)));
    acc += act_ld(act_st(sig * act_ld(normed[idx])));
  }
  const OxilActT m_val = act_st(acc / float(p.HC));
  mixed_out[size_t(tok) * size_t(p.H) + size_t(c)] = m_val;

  if (p.tap_slot >= 0) {
    OxilActT t_val = m_val;
    if (p.tap_mode == 1u) {
      float hsum = 0.0f;
      for (uint s = 0u; s < p.HC; ++s) hsum += act_ld(hyper[base + size_t(s) * size_t(p.H)]);
      t_val = act_st(hsum / float(p.HC));
    }
    const size_t t_dst = (size_t(tok) * size_t(p.total_taps) + size_t(p.tap_slot)) * size_t(p.H) + size_t(c);
    taps_out[t_dst] = t_val;
  }
}

struct Q4PleParams {
  uint L;
  uint H;
  uint HC;
  uint state_len;
  uint kernel_size;
  uint dilation;
  float eps;
  float inv_sqrt_h;
  uint nk_groups;
  uint nq_groups;
  uint nc_groups;
  uint pad;
  uint parent_packed[4];
  uint depth_packed[4];
};

// Fused PLE gating + 3x zero-centered RMSNorm (`norm_key`, `norm_query`, `norm_conv`).
// `kv [L, (HC + 1) * H]` holds `[k_proj (HC*H) ; values (H)]`.
// Grid: {1, L * HC, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ple_gate_norm(
    const device OxilActT* kv [[buffer(0)]],
    const device OxilActT* hyper [[buffer(1)]],
    const device OxilActT* norm_key [[buffer(2)]],
    const device OxilActT* norm_query [[buffer(3)]],
    const device OxilActT* norm_conv [[buffer(4)]],
    device OxilActT* gated_out [[buffer(5)]],
    device OxilActT* normed_out [[buffer(6)]],
    constant Q4PleParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const uint tok = row / p.HC;
  const uint s = row % p.HC;
  if (tok >= p.L) return;

  const size_t kv_stride = size_t(p.HC + 1u) * size_t(p.H);
  const device OxilActT* kp = kv + size_t(tok) * kv_stride + size_t(s) * size_t(p.H);
  const device OxilActT* vp = kv + size_t(tok) * kv_stride + size_t(p.HC) * size_t(p.H);
  const device OxilActT* qp = hyper + size_t(row) * size_t(p.H);

  float sk = 0.0f, sq = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float kv_v = act_ld(kp[c]);
    const float qv_v = act_ld(qp[c]);
    sk = fma(kv_v, kv_v, sk);
    sq = fma(qv_v, qv_v, sq);
  }
  sk = simd_sum(sk);
  sq = simd_sum(sq);
  threadgroup float sm_k[8], sm_q[8], sm_d[8], sm_g[8];
  if (lane == 0u) { sm_k[sg] = sk; sm_q[sg] = sq; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tk = 0.0f, tq = 0.0f;
  for (int i = 0; i < 8; ++i) { tk += sm_k[i]; tq += sm_q[i]; }
  const float inv_k = metal::rsqrt(tk / float(p.H) + p.eps);
  const float inv_q = metal::rsqrt(tq / float(p.H) + p.eps);

  const device OxilActT* nkp = norm_key + size_t(s % p.nk_groups) * size_t(p.H);
  const device OxilActT* nqp = norm_query + size_t(s % p.nq_groups) * size_t(p.H);
  const device OxilActT* ncp = norm_conv + size_t(s % p.nc_groups) * size_t(p.H);

  float dot = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float kn = act_ld(act_st(act_ld(kp[c]) * inv_k * (1.0f + act_ld(nkp[c]))));
    const float qn = act_ld(act_st(act_ld(qp[c]) * inv_q * (1.0f + act_ld(nqp[c]))));
    dot = fma(kn, qn, dot);
  }
  dot = simd_sum(dot);
  if (lane == 0u) sm_d[sg] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gdot = 0.0f;
  for (int i = 0; i < 8; ++i) gdot += sm_d[i];
  const float scaled = gdot * p.inv_sqrt_h;
  const float mag = metal::sqrt(metal::max(metal::abs(scaled), 1e-6f));
  const float gate = (scaled > 0.0f) ? mag : ((scaled < 0.0f) ? -mag : 0.0f);
  const float sig = act_ld(act_st(oxil_sigmoid(gate)));

  device OxilActT* gout = gated_out + size_t(row) * size_t(p.H);
  device OxilActT* nout = normed_out + size_t(row) * size_t(p.H);
  float sgv = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const OxilActT gv = act_st(sig * act_ld(vp[c]));
    gout[c] = gv;
    const float vf = act_ld(gv);
    sgv = fma(vf, vf, sgv);
  }
  sgv = simd_sum(sgv);
  if (lane == 0u) sm_g[sg] = sgv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tgv = 0.0f;
  for (int i = 0; i < 8; ++i) tgv += sm_g[i];
  const float inv_gv = metal::rsqrt(tgv / float(p.H) + p.eps);
  for (uint c = tid; c < p.H; c += 256u) {
    nout[c] = act_st(act_ld(gout[c]) * inv_gv * (1.0f + act_ld(ncp[c])));
  }
}

// Dilated depthwise PLE conv1d + SiLU + residual add to `hyper` (linear OR 2-branch tree!).
// Never overwrites `prev_state` during verify so rollback is 100% zero-clobber!
// Grid: {ceil(HC*H / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ple_conv_add(
    const device OxilActT* prev_state [[buffer(0)]],
    const device OxilActT* normed [[buffer(1)]],
    const device OxilActT* gated_vals [[buffer(2)]],
    const device OxilActT* conv_w [[buffer(3)]],
    const device OxilActT* hyper_in [[buffer(4)]],
    device OxilActT* hyper_out [[buffer(5)]],
    constant Q4PleParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint c = tgp.x * 256u + tid;
  const uint width = p.HC * p.H;
  if (tok >= p.L || c >= width) return;

  const uint depth = (p.depth_packed[tok >> 2u] >> ((tok & 3u) * 8u)) & 0xFFu;
  float acc = 0.0f;
  for (uint j = 0u; j < p.kernel_size; ++j) {
    // Chronological position inside `[prev_state (state_len) | path (depth + 1)]`:
    // Output at `depth` aligns tap `j` with index `depth + j * dilation`!
    const uint pos = depth + j * p.dilation;
    float x_val;
    if (pos < p.state_len) {
      x_val = act_ld(prev_state[size_t(pos) * size_t(width) + size_t(c)]);
    } else {
      const uint path_i = pos - p.state_len;
      uint src_tok = tok;
      uint rem = (depth > path_i) ? (depth - path_i) : 0u;
      while (rem > 0u) {
        src_tok = (p.parent_packed[src_tok >> 2u] >> ((src_tok & 3u) * 8u)) & 0xFFu;
        --rem;
      }
      x_val = act_ld(normed[size_t(src_tok) * size_t(width) + size_t(c)]);
    }
    acc = fma(x_val, act_ld(conv_w[size_t(c) * size_t(p.kernel_size) + size_t(j)]), acc);
  }
  const float cv = act_ld(act_st(acc));
  const float sig = oxil_sigmoid(cv);
  const float silu_v = act_ld(act_st(cv * sig));
  const size_t dst = size_t(tok) * size_t(width) + size_t(c);
  const float delta = act_ld(act_st(act_ld(gated_vals[dst]) + silu_v));
  hyper_out[dst] = act_st(act_ld(hyper_in[dst]) + delta);
}

struct Q4PleCommitParams {
  uint width;
  uint state_len;
  uint keep;
  uint pad;
  uint commit_idx[16];
};

// Commits exact trailing `state_len` PLE conv frames in-place from `[prev_state | normed[commit_idx]]`.
// Grid: {ceil(width / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ple_commit_state(
    device OxilActT* ple_state [[buffer(0)]],
    const device OxilActT* normed [[buffer(1)]],
    constant Q4PleCommitParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint c = tgp.x * 256u + tid;
  if (c >= p.width || p.state_len == 0u) return;
  const uint sl = p.state_len;
  const uint keep = p.keep;
  // Read into registers before writing in-place (sl <= 16 in Qwen4: (K_ple-1)*ngram_size).
  OxilActT buf[16];
  for (uint i = 0u; i < sl; ++i) {
    const uint pos = keep + i;  // inside `[prev_state (sl) | kept (keep)]`
    if (pos < sl) {
      buf[i] = ple_state[size_t(pos) * size_t(p.width) + size_t(c)];
    } else {
      const uint src_tok = p.commit_idx[pos - sl];
      buf[i] = normed[size_t(src_tok) * size_t(p.width) + size_t(c)];
    }
  }
  for (uint i = 0u; i < sl; ++i) {
    ple_state[size_t(i) * size_t(p.width) + size_t(c)] = buf[i];
  }
}

struct Q4CopySliceParams {
  uint L;
  uint part_n;
  uint total_n;
  uint col_off;
};

// Copies a contiguous `[L, part_n]` sub-linear result into `[L, total_n]` at `col_off` (ConcatRows).
// Grid: {ceil(part_n / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_copy_col_slice(
    const device OxilActT* src [[buffer(0)]],
    device OxilActT* dst [[buffer(1)]],
    constant Q4CopySliceParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (row >= p.L || c >= p.part_n) return;
  dst[size_t(row) * size_t(p.total_n) + size_t(p.col_off + c)] =
      src[size_t(row) * size_t(p.part_n) + size_t(c)];
}
)";
  return src;
}

}  // namespace oxil::metal
