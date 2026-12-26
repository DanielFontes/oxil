#pragma once

#include <string>

namespace oxil::metal {

// Shared Metal 3.1/3.2/4.0 helpers, exact FP8 E4M3fn & MXFP4 E2M1 LUTs, and Wide Residual 3-stream
// kernels for Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`).
inline std::string build_mistral5_preamble() {
  return R"(
#include <metal_stdlib>
using namespace metal;

inline float m5_bf16_ld(ushort h) {
  return as_type<float>(uint(h) << 16u);
}

inline float4 m5_bf16x4_ld(ushort4 v) {
  return as_type<float4>(uint4(v) << 16u);
}

inline ushort m5_bf16_st(float f) {
  const uint u = as_type<uint>(f);
  const uint lsb = (u >> 16u) & 1u;
  return ushort((u + 0x7FFFu + lsb) >> 16u);
}

inline float m5_bf16_round(float f) {
  return m5_bf16_ld(m5_bf16_st(f));
}

inline float m5_sigmoid(float x) {
  return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float m5_silu(float x) {
  return x * m5_sigmoid(x);
}

inline float m5_ue8m0(uint8_t e) {
  return (e == 0u || e == 255u) ? 0.0f : as_type<float>(uint(e) << 23u);
}

// Exact Mistral 5 clamped squared-ReLU with BF16 rounding point (`moe.py:195-199`).
inline float m5_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  const float c = m5_bf16_round(clamp_scale * metal::precise::tanh(x * inv_clamp_scale));
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

// Exact OCP MXFP4 E2M1 16-entry lookup table.
constant float kM5Fp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact branchless IEEE OCP FP8 E4M3fn decode (`1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF -> 0.0`).
inline float m5_fp8_e4m3(uint8_t b) {
  const uint u = uint(b);
  const uint s = (u & 0x80u) << 24u;
  const uint em = u & 0x7Fu;
  const float f_norm = as_type<float>(s | ((em + 960u) << 20u));
  const float f_sub = as_type<float>(s | as_type<uint>(float(em) * (1.0f / 512.0f)));
  return (em == 0x7Fu) ? 0.0f : ((em < 8u) ? f_sub : f_norm);
}

// Vectorized branchless FP8 E4M3fn -> half4 decode (0-ULP bit-exact for ALL 256 byte patterns!).
// Eliminates I2F + FMUL subnormal path and uses Apple Silicon dual-issue 16-bit vector ALU.
inline half4 m5_fp8_e4m3_h4(uchar4 q) {
  const ushort4 u = ushort4(q);
  const ushort4 s = (u & 0x80u) << 8u;
  const ushort4 em = u & 0x7Fu;
  const half4 f_norm = as_type<half4>(s | ushort4((em + 64u) << 7u));
  const half4 f_sub = as_type<half4>(
      s | as_type<ushort4>(as_type<half4>(ushort4(0x2400u | (em << 7u))) - half4(0.015625h)));
  return select(select(f_norm, f_sub, em < 8u), half4(0.0h), em == 0x7Fu);
}

// Alignment-safe zero-copy vector loads (0% overhead when 4B/8B/16B aligned; exact byte fallback
// for unaligned MLX `save_safetensors` shards whose `8 + header_len` is not 16B aligned).
inline uchar4 m5_ld_uchar4_safe(const device uint8_t* p) {
  if ((ulong(p) & 3ULL) == 0ULL) return *reinterpret_cast<const device uchar4*>(p);
  return uchar4(p[0], p[1], p[2], p[3]);
}
inline uint2 m5_ld_uint2_safe(const device uint8_t* p) {
  if ((ulong(p) & 7ULL) == 0ULL) return *reinterpret_cast<const device uint2*>(p);
  return uint2(as_type<uint>(m5_ld_uchar4_safe(p)), as_type<uint>(m5_ld_uchar4_safe(p + 4u)));
}
inline uint4 m5_ld_uint4_safe(const device uint8_t* p) {
  if ((ulong(p) & 15ULL) == 0ULL) return *reinterpret_cast<const device uint4*>(p);
  return uint4(as_type<uint>(m5_ld_uchar4_safe(p)), as_type<uint>(m5_ld_uchar4_safe(p + 4u)),
               as_type<uint>(m5_ld_uchar4_safe(p + 8u)), as_type<uint>(m5_ld_uchar4_safe(p + 12u)));
}
inline ushort4 m5_ld_ushort4_safe(const device ushort* p) {
  if ((ulong(p) & 7ULL) == 0ULL) return *reinterpret_cast<const device ushort4*>(p);
  return ushort4(p[0], p[1], p[2], p[3]);
}
)";
}

inline std::string build_mistral5_common_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5EmbedParams {
  uint T;
  uint D;
  uint num_streams;
  uint pad0;
};

// Zero-copy embedding lookup directly from mmap'd `tok_embeddings.weight` [V, D] BF16
// into Wide Residual streams [T, num_streams, D] BF16 (or [T, D] when num_streams == 1).
kernel void oxil_m5_embed_init(
    const device ushort* embed_w [[buffer(0)]],
    const device uint* token_ids [[buffer(1)]],
    device ushort* streams_out [[buffer(2)]],
    constant M5EmbedParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint d = tid.x;
  const uint t = tid.y;
  if (d >= p.D || t >= p.T) return;
  const uint tok = token_ids[t];
  const ushort v = embed_w[size_t(tok) * size_t(p.D) + size_t(d)];
  const size_t base = size_t(t) * size_t(p.num_streams) * size_t(p.D);
  for (uint s = 0u; s < p.num_streams; ++s) {
    streams_out[base + size_t(s) * size_t(p.D) + size_t(d)] = v;
  }
}

struct M5EmbedFromIdParams {
  uint D;
  uint vocab_size;
  uint bits;       // 0 = BF16, 16 = F16, 8 = Affine Q8, 4 = Affine Q4
  uint gs;         // 32 / 64 / 128
  uint sb_is_f16;
  uint pad0;
};

inline ushort m5_ld_u16_bytes(const device uint8_t* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline float m5_ld_sb16_bytes(const device uint8_t* p, uint is_f16) {
  const ushort h = m5_ld_u16_bytes(p);
  return (is_f16 != 0u) ? float(as_type<half>(h)) : m5_bf16_ld(h);
}

// GPU-driven single-token embedding lookup reading `tok_id_ptr[0]` directly from `argmax_out_buf`!
// Enables 1-CB multi-step MTP drafting (`d = 1..3`) with ZERO CPU<->GPU round-trips between steps!
// Alignment-safe for arbitrary safetensors offsets (`BF16`, `F16`, `Q8`, `Q4`).
// Grid: {ceil(D / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_embed_from_id(
    const device uint8_t* emb_raw [[buffer(0)]],
    const device uint8_t* sc_raw [[buffer(1)]],
    const device uint8_t* bi_raw [[buffer(2)]],
    const device uint* tok_id_ptr [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    constant M5EmbedFromIdParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.D) return;
  const uint tok = metal::min(tok_id_ptr[0], p.vocab_size - 1u);
  if (p.bits == 0u) {
    const size_t off = (size_t(tok) * size_t(p.D) + size_t(tid)) * 2u;
    out_bf16[tid] = m5_ld_u16_bytes(emb_raw + off);
  } else if (p.bits == 16u) {
    const size_t off = (size_t(tok) * size_t(p.D) + size_t(tid)) * 2u;
    const ushort h = m5_ld_u16_bytes(emb_raw + off);
    out_bf16[tid] = m5_bf16_st(float(as_type<half>(h)));
  } else {
    const uint n_groups = p.D / p.gs;
    const uint g = tid / p.gs;
    const size_t sb_off = (size_t(tok) * size_t(n_groups) + size_t(g)) * 2u;
    const float sc = m5_ld_sb16_bytes(sc_raw + sb_off, p.sb_is_f16);
    const float bi = m5_ld_sb16_bytes(bi_raw + sb_off, p.sb_is_f16);
    float qv;
    if (p.bits == 8u) {
      qv = float(emb_raw[size_t(tok) * size_t(p.D) + size_t(tid)]);
    } else {
      const uint8_t packed = emb_raw[size_t(tok) * size_t(p.D >> 1u) + size_t(tid >> 1u)];
      qv = float(((tid & 1u) == 0u) ? (packed & 0x0Fu) : (packed >> 4u));
    }
    out_bf16[tid] = m5_bf16_st(fma(qv, sc, bi));
  }
}

struct M5WideReadParams {
  uint T;
  uint D;
  uint num_streams;
  uint has_read2;
  float eps;
  float pad0;
};

// Fused Wide Residual Read + RMSNorm (supports 1 or 2 simultaneous reads: mixer + shortcut MoE!).
// Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_wide_read_norm(
    const device ushort* streams [[buffer(0)]],
    const device ushort* read_logit1 [[buffer(1)]],
    const device ushort* norm_w1 [[buffer(2)]],
    device ushort* out1 [[buffer(3)]],
    const device ushort* read_logit2 [[buffer(4)]],
    const device ushort* norm_w2 [[buffer(5)]],
    device ushort* out2 [[buffer(6)]],
    constant M5WideReadParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const device ushort* row = streams + size_t(t) * size_t(p.num_streams) * size_t(p.D);

  float f1[4], f2[4];
  const bool preact = (p.pad0 != 0.0f);
  const device float* r1_f32 = reinterpret_cast<const device float*>(read_logit1);
  const device float* r2_f32 = reinterpret_cast<const device float*>(read_logit2);
  for (uint s = 0u; s < p.num_streams; ++s) {
    f1[s] = preact ? r1_f32[s] : m5_bf16_round(m5_sigmoid(m5_bf16_ld(read_logit1[s])));
    if (p.has_read2 != 0u) {
      f2[s] = preact ? r2_f32[s] : m5_bf16_round(m5_sigmoid(m5_bf16_ld(read_logit2[s])));
    }
  }

  float ss1 = 0.0f;
  float ss2 = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    float m1 = 0.0f;
    float m2 = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
      const float x = m5_bf16_ld(row[size_t(s) * size_t(p.D) + size_t(d)]);
      m1 = fma(f1[s], x, m1);
      if (p.has_read2 != 0u) m2 = fma(f2[s], x, m2);
    }
    const float r1 = m5_bf16_round(m1);
    ss1 += r1 * r1;
    if (p.has_read2 != 0u) {
      const float r2 = m5_bf16_round(m2);
      ss2 += r2 * r2;
    }
  }

  threadgroup float sh1[8];
  threadgroup float sh2[8];
  ss1 = simd_sum(ss1);
  ss2 = simd_sum(ss2);
  if (lane == 0u) {
    sh1[sg] = ss1;
    sh2[sg] = ss2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot1 = 0.0f, tot2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    tot1 += sh1[i];
    tot2 += sh2[i];
  }
  const float inv1 = metal::rsqrt(tot1 / float(p.D) + p.eps);
  const float inv2 = (p.has_read2 != 0u) ? metal::rsqrt(tot2 / float(p.D) + p.eps) : 0.0f;

  device ushort* dst1 = out1 + size_t(t) * size_t(p.D);
  device ushort* dst2 = out2 + size_t(t) * size_t(p.D);
  for (uint d = tid; d < p.D; d += 256u) {
    float m1 = 0.0f;
    float m2 = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
      const float x = m5_bf16_ld(row[size_t(s) * size_t(p.D) + size_t(d)]);
      m1 = fma(f1[s], x, m1);
      if (p.has_read2 != 0u) m2 = fma(f2[s], x, m2);
    }
    dst1[d] = m5_bf16_st(m5_bf16_round(m1) * inv1 * m5_bf16_ld(norm_w1[d]));
    if (p.has_read2 != 0u) {
      dst2[d] = m5_bf16_st(m5_bf16_round(m2) * inv2 * m5_bf16_ld(norm_w2[d]));
    }
  }
}

struct M5WideWriteParams {
  uint T;
  uint D;
  uint num_streams;
  uint has_extra;
  float max_forget;
  float pad0;
};

// In-place Wide Residual Write:
//   write[s] = sigmoid(write_logit[s]) * 2.0
//   ret[s]   = 1.0 - max_forget * sigmoid(-retention_logit[s])
//   stream[s] = bf16(stream[s] * ret[s] + (upd + extra_upd) * write[s])
kernel void oxil_m5_wide_write(
    device ushort* streams [[buffer(0)]],
    const device ushort* upd [[buffer(1)]],
    const device ushort* extra_upd [[buffer(2)]],
    const device ushort* write_logit [[buffer(3)]],
    const device ushort* retention_logit [[buffer(4)]],
    constant M5WideWriteParams& p [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint d = tid.x;
  const uint t = tid.y;
  if (d >= p.D || t >= p.T) return;
  float u = m5_bf16_ld(upd[size_t(t) * size_t(p.D) + size_t(d)]);
  if (p.has_extra != 0u) {
    u += m5_bf16_ld(extra_upd[size_t(t) * size_t(p.D) + size_t(d)]);
  }
  device ushort* row = streams + size_t(t) * size_t(p.num_streams) * size_t(p.D);
  if (p.max_forget < 0.0f) {
    const device float* wf = reinterpret_cast<const device float*>(write_logit);
    const device float* mf = reinterpret_cast<const device float*>(retention_logit);
    float prev_s[4];
    for (uint s = 0u; s < p.num_streams; ++s) {
      prev_s[s] = m5_bf16_ld(row[size_t(s) * size_t(p.D) + size_t(d)]);
    }
    for (uint s = 0u; s < p.num_streams; ++s) {
      float acc = u * wf[s];
      for (uint k = 0u; k < p.num_streams; ++k) {
        acc = fma(mf[s * p.num_streams + k], prev_s[k], acc);
      }
      row[size_t(s) * size_t(p.D) + size_t(d)] = m5_bf16_st(acc);
    }
  } else {
    for (uint s = 0u; s < p.num_streams; ++s) {
      const float w = m5_sigmoid(m5_bf16_ld(write_logit[s])) * 2.0f;
      const float ret = fma(m5_sigmoid(-m5_bf16_ld(retention_logit[s])), -p.max_forget, 1.0f);
      const size_t idx = size_t(s) * size_t(p.D) + size_t(d);
      const float cur = m5_bf16_ld(row[idx]);
      row[idx] = m5_bf16_st(fma(u, w, cur * ret));
    }
  }
}

struct M5WideFusedParams {
  uint T;
  uint D;
  uint num_streams;
  uint has_extra;
  uint has_read2;
  uint pad0;
  float max_forget;
  float eps;
};

// Fused Wide Residual Write + Read + RMSNorm (0-ULP bit-identical to wide_write + wide_read_norm,
// eliminates 71 full-GPU drain barriers and 71 `streams` round-trips per forward pass!).
// Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_wide_write_read_norm(
    device ushort* streams [[buffer(0)]],
    const device ushort* upd [[buffer(1)]],
    const device ushort* extra_upd [[buffer(2)]],
    const device ushort* write_logit [[buffer(3)]],
    const device ushort* retention_logit [[buffer(4)]],
    const device ushort* read_logit1 [[buffer(5)]],
    const device ushort* norm_w1 [[buffer(6)]],
    device ushort* out1 [[buffer(7)]],
    const device ushort* read_logit2 [[buffer(8)]],
    const device ushort* norm_w2 [[buffer(9)]],
    device ushort* out2 [[buffer(10)]],
    constant M5WideFusedParams& p [[buffer(11)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  device ushort* row = streams + size_t(t) * size_t(p.num_streams) * size_t(p.D);
  const device ushort* u_row = upd + size_t(t) * size_t(p.D);
  const device ushort* e_row = extra_upd + size_t(t) * size_t(p.D);

  const bool preact = (p.max_forget < 0.0f);
  const device float* wf = reinterpret_cast<const device float*>(write_logit);
  const device float* mf = reinterpret_cast<const device float*>(retention_logit);
  const device float* r1_f32 = reinterpret_cast<const device float*>(read_logit1);
  const device float* r2_f32 = reinterpret_cast<const device float*>(read_logit2);
  float ww[4], rr[4], f1[4], f2[4];
  for (uint s = 0u; s < p.num_streams; ++s) {
    ww[s] = preact ? wf[s] : (m5_sigmoid(m5_bf16_ld(write_logit[s])) * 2.0f);
    rr[s] = preact ? mf[s * p.num_streams + s]
                   : fma(m5_sigmoid(-m5_bf16_ld(retention_logit[s])), -p.max_forget, 1.0f);
    f1[s] = preact ? r1_f32[s] : m5_bf16_round(m5_sigmoid(m5_bf16_ld(read_logit1[s])));
    if (p.has_read2 != 0u) {
      f2[s] = preact ? r2_f32[s] : m5_bf16_round(m5_sigmoid(m5_bf16_ld(read_logit2[s])));
    }
  }

  float r1_cache[12];
  float r2_cache[12];
  const bool use_reg = (p.D <= 3072u);
  float ss1 = 0.0f;
  float ss2 = 0.0f;
  uint it = 0u;
  for (uint d = tid; d < p.D; d += 256u, ++it) {
    float u = m5_bf16_ld(u_row[d]);
    if (p.has_extra != 0u) u += m5_bf16_ld(e_row[d]);
    float m1 = 0.0f;
    float m2 = 0.0f;
    if (preact) {
      float prev_s[4];
      for (uint s = 0u; s < p.num_streams; ++s) {
        prev_s[s] = m5_bf16_ld(row[size_t(s) * size_t(p.D) + size_t(d)]);
      }
      for (uint s = 0u; s < p.num_streams; ++s) {
        float acc = u * ww[s];
        for (uint k = 0u; k < p.num_streams; ++k) {
          acc = fma(mf[s * p.num_streams + k], prev_s[k], acc);
        }
        const ushort nv = m5_bf16_st(acc);
        row[size_t(s) * size_t(p.D) + size_t(d)] = nv;
        const float x = m5_bf16_ld(nv);
        m1 = fma(f1[s], x, m1);
        if (p.has_read2 != 0u) m2 = fma(f2[s], x, m2);
      }
    } else {
      for (uint s = 0u; s < p.num_streams; ++s) {
        const size_t idx = size_t(s) * size_t(p.D) + size_t(d);
        const float cur = m5_bf16_ld(row[idx]);
        const ushort nv = m5_bf16_st(fma(u, ww[s], cur * rr[s]));
        row[idx] = nv;
        const float x = m5_bf16_ld(nv);
        m1 = fma(f1[s], x, m1);
        if (p.has_read2 != 0u) m2 = fma(f2[s], x, m2);
      }
    }
    const float r1 = m5_bf16_round(m1);
    ss1 += r1 * r1;
    if (use_reg) r1_cache[it] = r1;
    if (p.has_read2 != 0u) {
      const float r2 = m5_bf16_round(m2);
      ss2 += r2 * r2;
      if (use_reg) r2_cache[it] = r2;
    }
  }

  threadgroup float sh1[8];
  threadgroup float sh2[8];
  ss1 = simd_sum(ss1);
  ss2 = simd_sum(ss2);
  if (lane == 0u) {
    sh1[sg] = ss1;
    sh2[sg] = ss2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot1 = 0.0f, tot2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    tot1 += sh1[i];
    tot2 += sh2[i];
  }
  const float inv1 = metal::rsqrt(tot1 / float(p.D) + p.eps);
  const float inv2 = (p.has_read2 != 0u) ? metal::rsqrt(tot2 / float(p.D) + p.eps) : 0.0f;

  device ushort* dst1 = out1 + size_t(t) * size_t(p.D);
  device ushort* dst2 = out2 + size_t(t) * size_t(p.D);
  if (use_reg) {
    uint it2 = 0u;
    for (uint d = tid; d < p.D; d += 256u, ++it2) {
      dst1[d] = m5_bf16_st(r1_cache[it2] * inv1 * m5_bf16_ld(norm_w1[d]));
      if (p.has_read2 != 0u) {
        dst2[d] = m5_bf16_st(r2_cache[it2] * inv2 * m5_bf16_ld(norm_w2[d]));
      }
    }
  } else {
    for (uint d = tid; d < p.D; d += 256u) {
      float m1 = 0.0f;
      float m2 = 0.0f;
      for (uint s = 0u; s < p.num_streams; ++s) {
        const float x = m5_bf16_ld(row[size_t(s) * size_t(p.D) + size_t(d)]);
        m1 = fma(f1[s], x, m1);
        if (p.has_read2 != 0u) m2 = fma(f2[s], x, m2);
      }
      dst1[d] = m5_bf16_st(m5_bf16_round(m1) * inv1 * m5_bf16_ld(norm_w1[d]));
      if (p.has_read2 != 0u) {
        dst2[d] = m5_bf16_st(m5_bf16_round(m2) * inv2 * m5_bf16_ld(norm_w2[d]));
      }
    }
  }
}

struct M5NormParams {
  uint T;
  uint D;
  uint add_residual;
  uint pad0;
  float eps;
  float pad1;
};

// Standard RMSNorm (or fused residual add + RMSNorm when `add_residual != 0`).
// Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_rmsnorm(
    const device ushort* x_in [[buffer(0)]],
    device ushort* residual_io [[buffer(1)]],
    const device ushort* weight [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant M5NormParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const device ushort* xr = x_in + size_t(t) * size_t(p.D);
  device ushort* rr = residual_io + size_t(t) * size_t(p.D);
  device ushort* dst = out + size_t(t) * size_t(p.D);

  float ss = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    float v = m5_bf16_ld(xr[d]);
    if (p.add_residual != 0u) {
      v = m5_bf16_round(v + m5_bf16_ld(rr[d]));
      rr[d] = m5_bf16_st(v);
    }
    ss += v * v;
  }
  threadgroup float sh[8];
  ss = simd_sum(ss);
  if (lane == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += sh[i];
  const float inv = metal::rsqrt(tot / float(p.D) + p.eps);
  for (uint d = tid; d < p.D; d += 256u) {
    const float v = (p.add_residual != 0u) ? m5_bf16_ld(rr[d]) : m5_bf16_ld(xr[d]);
    dst[d] = m5_bf16_st(v * inv * m5_bf16_ld(weight[d]));
  }
}

// MTP Megatron input prep: concat(RMSNorm(embed, norm_e), RMSNorm(hidden, norm_h)) -> [T, 2*D] BF16.
// Grid: {T, 2, 1} (tgp.y == 0 -> embed half, tgp.y == 1 -> hidden half), TG: {256, 1, 1}.
kernel void oxil_m5_mtp_concat_norm(
    const device ushort* embed_in [[buffer(0)]],
    const device ushort* hidden_in [[buffer(1)]],
    const device ushort* norm_e [[buffer(2)]],
    const device ushort* norm_h [[buffer(3)]],
    device ushort* concat_out [[buffer(4)]],
    constant M5NormParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp.x;
  const uint half_idx = tgp.y;
  if (t >= p.T) return;
  const device ushort* src = ((half_idx == 0u) ? embed_in : hidden_in) + size_t(t) * size_t(p.D);
  const device ushort* w = (half_idx == 0u) ? norm_e : norm_h;
  device ushort* dst = concat_out + size_t(t) * size_t(2u * p.D) + size_t(half_idx) * size_t(p.D);

  float ss = 0.0f;
  for (uint d = tid; d < p.D; d += 256u) {
    const float v = m5_bf16_ld(src[d]);
    ss += v * v;
  }
  threadgroup float sh[8];
  ss = simd_sum(ss);
  if (lane == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0u; i < 8u; ++i) tot += sh[i];
  const float inv = metal::rsqrt(tot / float(p.D) + p.eps);
  for (uint d = tid; d < p.D; d += 256u) {
    dst[d] = m5_bf16_st(m5_bf16_ld(src[d]) * inv * m5_bf16_ld(w[d]));
  }
}

// Elementwise BF16 add: out[i] = bf16(a[i] + b[i]).
kernel void oxil_m5_add_bf16(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < count) {
    out[tid] = m5_bf16_st(m5_bf16_ld(a[tid]) + m5_bf16_ld(b[tid]));
  }
}
)";
  return src;
}

}  // namespace oxil::metal
