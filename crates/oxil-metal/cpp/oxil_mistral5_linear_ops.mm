#include "oxil_mistral5_runtime.hpp"
#include "oxil_nax_reg.hpp"

#include "shaders/mistral5_affine_linear.hpp"
#include "shaders/mistral5_nax.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

struct M5LinearParamsHost {
  std::uint32_t T, N, K, apply_relu2, out_f32, scale_is_f32;
  float clamp_scale, inv_clamp_scale;
};

struct M5ArgmaxParamsHost {
  std::uint32_t T, V, n_blocks, pad0;
};

struct M5LmHeadArgmaxParamsHost {
  std::uint32_t T, V, K, n_blocks;
};

inline float bf16_ld_cpu(std::uint16_t h) {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float f16_ld_cpu(std::uint16_t h) {
  const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16u;
  const std::uint32_t exp = (h >> 10u) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  std::uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return (sign != 0u) ? -f : f;
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13u);
  } else {
    bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline std::uint16_t f32_to_bf16_cpu(float f) {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline float ld16_cpu(std::uint16_t h, bool is_f16) {
  return is_f16 ? f16_ld_cpu(h) : bf16_ld_cpu(h);
}

// LSB-first `bits`-wide element `i` of an MLX packed affine row.
inline std::uint32_t affine_elem_cpu(const std::uint8_t* row, std::size_t i, std::uint32_t bits) {
  const std::size_t bit = i * bits;
  const std::uint32_t shift = static_cast<std::uint32_t>(bit & 7u);
  std::uint32_t v = row[bit >> 3u];
  if (shift + bits > 8u) v |= std::uint32_t(row[(bit >> 3u) + 1u]) << 8u;
  return (v >> shift) & ((1u << bits) - 1u);
}

}  // namespace

void m5_init_extra_psos(Mistral5PsoTable& tbl) {
  auto& ctx = OxilContext::instance();
  const std::string aff_src = build_mistral5_affine_linear_source();
  auto get31 = [&](const char* key, const std::string& src, const char* fn) {
    return ctx.get_pipeline(key, src.c_str(), fn, 31u);
  };
  tbl.q8_gemv = get31("m5_q8_gemv", aff_src, "oxil_m5_q8_gemv");
  tbl.q8_gemv_t4 = get31("m5_q8_gemv_t4_v2", aff_src, "oxil_m5_q8_gemv_t4");
  tbl.q8_gemm_m8 = get31("m5_q8_gemm_m8", aff_src, "oxil_m5_q8_gemm_m8");
  tbl.q8_gemm_mma = get31("m5_q8_gemm_mma_v2", aff_src, "oxil_m5_q8_gemm_mma");
  tbl.q8_lm_head_argmax = get31("m5_q8_lm_head_argmax_v2", aff_src, "oxil_m5_q8_lm_head_argmax");
  tbl.q4_gemv = get31("m5_q4_gemv", aff_src, "oxil_m5_q4_gemv");
  tbl.q4_gemv_t4 = get31("m5_q4_gemv_t4_v2", aff_src, "oxil_m5_q4_gemv_t4");
  tbl.q4_gemm_m8 = get31("m5_q4_gemm_m8", aff_src, "oxil_m5_q4_gemm_m8");
  tbl.q4_gemm_mma = get31("m5_q4_gemm_mma_v2", aff_src, "oxil_m5_q4_gemm_mma");
  tbl.q4_lm_head_argmax = get31("m5_q4_lm_head_argmax_v2", aff_src, "oxil_m5_q4_lm_head_argmax");

  m5_init_affine_psos(tbl);
  m5_init_ggml_psos(tbl);

  if (ctx.caps().has_metal4_nax) {
    auto get40 = [&](const char* key, const char* fn) {
      return ctx.get_pipeline(key, kMistral5NaxSource, fn, 40u);
    };
    tbl.bf16_gemm_nax = get40("m5_bf16_gemm_nax_v3", "oxil_m5_bf16_gemm_nax");
    tbl.bf16_gemm_m32_nax = get40("m5_bf16_gemm_m32_nax_v3", "oxil_m5_bf16_gemm_m32_nax");
    tbl.bf16_gemm_m16_nax = get40("m5_bf16_gemm_m16_nax_v3", "oxil_m5_bf16_gemm_m16_nax");
    tbl.bf16_gemm_m8_nax = get40("m5_bf16_gemm_m8_nax_v3", "oxil_m5_bf16_gemm_m8_nax");
    tbl.fp8_gemm_nax = get40("m5_fp8_gemm_nax_v3", "oxil_m5_fp8_gemm_nax");
    tbl.fp8_gemm_m32_nax = get40("m5_fp8_gemm_m32_nax_v3", "oxil_m5_fp8_gemm_m32_nax");
    tbl.fp8_gemm_m16_nax = get40("m5_fp8_gemm_m16_nax_v3", "oxil_m5_fp8_gemm_m16_nax");
    tbl.fp8_gemm_m8_nax = get40("m5_fp8_gemm_m8_nax_v3", "oxil_m5_fp8_gemm_m8_nax");
    tbl.q8_gemm_nax = get40("m5_q8_gemm_nax_v3", "oxil_m5_q8_gemm_nax");
    tbl.q8_gemm_m32_nax = get40("m5_q8_gemm_m32_nax_v3", "oxil_m5_q8_gemm_m32_nax");
    tbl.q8_gemm_m16_nax = get40("m5_q8_gemm_m16_nax_v3", "oxil_m5_q8_gemm_m16_nax");
    tbl.q8_gemm_m8_nax = get40("m5_q8_gemm_m8_nax_v3", "oxil_m5_q8_gemm_m8_nax");
    tbl.q4_gemm_nax = get40("m5_q4_gemm_nax_v3", "oxil_m5_q4_gemm_nax");
    tbl.q4_gemm_m32_nax = get40("m5_q4_gemm_m32_nax_v3", "oxil_m5_q4_gemm_m32_nax");
    tbl.q4_gemm_m16_nax = get40("m5_q4_gemm_m16_nax_v3", "oxil_m5_q4_gemm_m16_nax");
    tbl.q4_gemm_m8_nax = get40("m5_q4_gemm_m8_nax_v3", "oxil_m5_q4_gemm_m8_nax");
    tbl.bf16_gemm_tn128_nax = get40("m5_bf16_gemm_tn128_nax_v1", "oxil_m5_bf16_gemm_tn128_nax");
    tbl.fp8_gemm_tn128_nax = get40("m5_fp8_gemm_tn128_nax_v1", "oxil_m5_fp8_gemm_tn128_nax");
    tbl.q8_gemm_tn128_nax = get40("m5_q8_gemm_tn128_nax_v1", "oxil_m5_q8_gemm_tn128_nax");
    tbl.q4_gemm_tn128_nax = get40("m5_q4_gemm_tn128_nax_v1", "oxil_m5_q4_gemm_tn128_nax");
    tbl.moe_w1_mxfp4_grp_nax = get40("m5_moe_w1_mxfp4_grp_nax_v4", "oxil_m5_moe_w1_mxfp4_grp_nax");
    tbl.moe_w2_mxfp4_grp_nax = get40("m5_moe_w2_mxfp4_grp_nax_v4", "oxil_m5_moe_w2_mxfp4_grp_nax");
    tbl.moe_w1_q3_grp_nax = get40("m5_moe_w1_q3_grp_nax_v4", "oxil_m5_moe_w1_q3_grp_nax");
    tbl.moe_w2_q3_grp_nax = get40("m5_moe_w2_q3_grp_nax_v4", "oxil_m5_moe_w2_q3_grp_nax");
  }
}

void m5_fill_cpu_embeds(
    const Mistral5EngineImpl& eng,
    const std::uint32_t* tokens,
    std::uint32_t T,
    std::uint32_t tok_shift,
    const std::uint32_t* mm_pos,
    const std::uint16_t* mm_bf16,
    std::size_t mm_count,
    std::uint32_t repeat_streams,
    void* dst_bf16) {
  const std::size_t D = eng.dim;
  const std::size_t row_b = D * 2u;
  const auto* emb_base =
      static_cast<const std::uint8_t*>(eng.shards[eng.tok_emb_shard].mmap_ptr) +
      eng.tok_emb_file_off;
  auto* dst = static_cast<std::uint8_t*>(dst_bf16);

  if (eng.tok_emb_bits == 0u) {
    for (std::uint32_t t = 0u; t < T; ++t) {
      const std::size_t tok = std::min<std::size_t>(tokens[t], eng.vocab_size - 1u);
      const auto* src_row = emb_base + tok * row_b;
      for (std::uint32_t rs = 0u; rs < repeat_streams; ++rs) {
        std::memcpy(dst + (std::size_t(t) * repeat_streams + rs) * row_b, src_row, row_b);
      }
    }
  } else if (eng.tok_emb_bits == 16u) {
    std::vector<std::uint16_t> tmp(D);
    for (std::uint32_t t = 0u; t < T; ++t) {
      const std::size_t tok = std::min<std::size_t>(tokens[t], eng.vocab_size - 1u);
      const auto* src_row = reinterpret_cast<const std::uint16_t*>(emb_base + tok * row_b);
      for (std::size_t d = 0u; d < D; ++d) tmp[d] = f32_to_bf16_cpu(f16_ld_cpu(src_row[d]));
      for (std::uint32_t rs = 0u; rs < repeat_streams; ++rs) {
        std::memcpy(dst + (std::size_t(t) * repeat_streams + rs) * row_b, tmp.data(), row_b);
      }
    }
  } else if ((eng.tok_emb_bits & kM5LinearGgmlFlag) != 0u) {
    const std::uint32_t gtype = eng.tok_emb_bits & 0xFFu;
    const std::size_t g_rb = oxil_ggml_row_bytes_cpu(gtype, static_cast<std::uint32_t>(D));
    std::vector<std::uint16_t> tmp(D);
    for (std::uint32_t t = 0u; t < T; ++t) {
      const std::size_t tok = std::min<std::size_t>(tokens[t], eng.vocab_size - 1u);
      const auto* src_row = emb_base + tok * g_rb;
      if (gtype == 0u) {
        const auto* fp = reinterpret_cast<const float*>(src_row);
        for (std::size_t d = 0u; d < D; ++d) tmp[d] = f32_to_bf16_cpu(fp[d]);
      } else if (gtype == 8u) {
        for (std::size_t b = 0u; b < D / 32u; ++b) {
          const auto* blk = src_row + b * 34u;
          const std::uint16_t h = static_cast<std::uint16_t>(blk[0] | (std::uint16_t(blk[1]) << 8u));
          const float sc = f16_ld_cpu(h);
          const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2u);
          for (std::size_t j = 0u; j < 32u; ++j) tmp[b * 32u + j] = f32_to_bf16_cpu(float(qs[j]) * sc);
        }
      } else {
        throw std::runtime_error("oxil-metal m5: unsupported GGML tok_embeddings type (expected BF16/F16/F32/Q8_0)");
      }
      for (std::uint32_t rs = 0u; rs < repeat_streams; ++rs) {
        std::memcpy(dst + (std::size_t(t) * repeat_streams + rs) * row_b, tmp.data(), row_b);
      }
    }
  } else {
    const std::size_t gs = std::max<std::size_t>(eng.tok_emb_gs, 1u);
    const std::size_t n_groups = D / gs;
    const std::size_t q_row_b = (D * eng.tok_emb_bits) / 8u;
    const auto* sc_base = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(eng.shards[eng.tok_emb_s_shard].mmap_ptr) +
        eng.tok_emb_s_off);
    const auto* bi_base = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(eng.shards[eng.tok_emb_b_shard].mmap_ptr) +
        eng.tok_emb_b_off);
    const bool is_f16 = eng.tok_emb_sb_f16;
    std::vector<std::uint16_t> tmp(D);
    for (std::uint32_t t = 0u; t < T; ++t) {
      const std::size_t tok = std::min<std::size_t>(tokens[t], eng.vocab_size - 1u);
      const auto* qr = emb_base + tok * q_row_b;
      const auto* sr = sc_base + tok * n_groups;
      const auto* br = bi_base + tok * n_groups;
      const std::uint32_t bits = eng.tok_emb_bits;
      for (std::size_t g = 0u; g < n_groups; ++g) {
        const float sc = ld16_cpu(sr[g], is_f16);
        const float bi = ld16_cpu(br[g], is_f16);
        for (std::size_t i = g * gs; i < (g + 1u) * gs; ++i) {
          tmp[i] = f32_to_bf16_cpu(std::fma(float(affine_elem_cpu(qr, i, bits)), sc, bi));
        }
      }
      for (std::uint32_t rs = 0u; rs < repeat_streams; ++rs) {
        std::memcpy(dst + (std::size_t(t) * repeat_streams + rs) * row_b, tmp.data(), row_b);
      }
    }
  }

  if (mm_pos && mm_bf16 && mm_count > 0u) {
    const auto* mm_bytes = reinterpret_cast<const std::uint8_t*>(mm_bf16);
    for (std::size_t i = 0u; i < mm_count; ++i) {
      const std::uint32_t p = mm_pos[i];
      if (p < tok_shift || p - tok_shift >= T) continue;
      const std::uint32_t dst_t = p - tok_shift;
      const auto* src_row = mm_bytes + i * row_b;
      for (std::uint32_t rs = 0u; rs < repeat_streams; ++rs) {
        std::memcpy(dst + (std::size_t(dst_t) * repeat_streams + rs) * row_b, src_row, row_b);
      }
    }
  }
}

void m5_encode_linear(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    const M5GpuLinear& lin,
    id<MTLBuffer> y_buf, std::size_t y_off,
    std::uint32_t T,
    bool apply_relu2,
    bool out_f32,
    float clamp_scale) {
  const M5LinearParamsHost lp{
      T, lin.out_dim, lin.in_dim,
      apply_relu2 ? 1u : 0u,
      out_f32 ? 1u : 0u,
      (lin.format == kM5GpuLinearAffine) ? lin.meta
                                         : ((lin.format >= 2u && lin.sb_is_f16) ? 2u : 0u),
      clamp_scale,
      (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f,
  };
  auto bind_linear = [&](id<MTLComputePipelineState> pso) {
    s.set_pipeline(pso);
    s.set_buffer(mk_buf(x_buf, x_off), 0u);
    s.set_buffer(mk_buf(lin.w_buf, lin.w_off), 1u);
    if (lin.format == 0u) {
      s.set_buffer(mk_buf(y_buf, y_off), 2u);
      s.set_bytes(&lp, sizeof(lp), 3u);
    } else if (lin.format == 1u) {
      s.set_buffer(mk_buf(lin.s_buf, lin.s_off), 2u);
      s.set_buffer(mk_buf(y_buf, y_off), 3u);
      s.set_bytes(&lp, sizeof(lp), 4u);
    } else {
      s.set_buffer(mk_buf(lin.s_buf, lin.s_off), 2u);
      s.set_buffer(mk_buf(lin.b_buf, lin.b_off), 3u);
      s.set_buffer(mk_buf(y_buf, y_off), 4u);
      s.set_bytes(&lp, sizeof(lp), 5u);
    }
  };

  if (lin.format == kM5GpuLinearGgml) {
    m5_encode_ggml_linear(s, psos, x_buf, x_off, lin, y_buf, y_off, T, apply_relu2, out_f32, clamp_scale);
    return;
  }
  if (lin.format == kM5GpuLinearAffine) {
    const bool aligned_qgemm =
        (lin.w_off & 7u) == 0u && (lin.s_off & 1u) == 0u && (lin.b_off & 1u) == 0u;
    if (!out_f32 && aligned_qgemm && OxilContext::instance().caps().has_metal32_bfloat) {
      m5_encode_affine_qgemm(s, psos, mk_buf(x_buf, x_off), lin, mk_buf(y_buf, y_off), T,
                             apply_relu2, &lp, sizeof(lp));
    } else {
      bind_linear(psos.aff.gemm);
      s.dispatch(MTLSizeMake((lin.out_dim + 3u) / 4u, T, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    return;
  }

  // Tier 2B Apple10/M5 Register-Direct NAX (`TM in {8, 16, 32}`, 0 B weight/act SRAM) for T = 3..32!
  if (s.using_metal4() && oxil_nax_reg_available() && T >= 3u && T <= 32u &&
      (lin.in_dim % 64u) == 0u && lin.format <= 3u && (lin.format != 0u || (lin.w_off % 16u) == 0u)) {
    const M5LinearRegDesc rd{
        mk_buf(lin.w_buf, lin.w_off),
        lin.s_buf ? mk_buf(lin.s_buf, lin.s_off) : BufRef{},
        lin.b_buf ? mk_buf(lin.b_buf, lin.b_off) : BufRef{},
        lin.out_dim, lin.in_dim, lin.format, lin.sb_is_f16};
    encode_m5_linear_nax_reg(s, nullptr, mk_buf(x_buf, x_off), rd, mk_buf(y_buf, y_off),
                             T, apply_relu2, out_f32, clamp_scale, 1u);
    return;
  }

  // Tier 2 Apple10/M5 Metal 4.0 Hardware Neural Accelerators (`TM in {8, 16, 32, 64}` for T >= 5).
  // `T <= 4` (MTP verify & small decode) stays on zero-SRAM-round-trip `gemv_t4`!
  const bool use_nax =
      s.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
      T >= 5u && (lin.in_dim % 64u) == 0u && psos.bf16_gemm_nax != nil &&
      (lin.format != 0u || (lin.w_off % 16u) == 0u);
  if (use_nax) {
    if (T >= 32u && lin.out_dim >= 1024u && (lin.out_dim % 128u) == 0u &&
        psos.bf16_gemm_tn128_nax != nil) {
      id<MTLComputePipelineState> pso = nil;
      if (lin.format == 0u) pso = psos.bf16_gemm_tn128_nax;
      else if (lin.format == 1u) pso = psos.fp8_gemm_tn128_nax;
      else if (lin.format == 2u) pso = psos.q8_gemm_tn128_nax;
      else pso = psos.q4_gemm_tn128_nax;
      bind_linear(pso);
      s.dispatch(
          MTLSizeMake((lin.out_dim + 127u) / 128u, (T + 63u) / 64u, 1u),
          MTLSizeMake(256u, 1u, 1u));
      return;
    }
    const std::uint32_t tm = (T <= 8u) ? 8u : ((T <= 16u) ? 16u : ((T <= 32u) ? 32u : 64u));
    auto pick = [&](id<MTLComputePipelineState> p8, id<MTLComputePipelineState> p16,
                    id<MTLComputePipelineState> p32, id<MTLComputePipelineState> p64) {
      return (tm == 8u) ? p8 : ((tm == 16u) ? p16 : ((tm == 32u) ? p32 : p64));
    };
    id<MTLComputePipelineState> pso = nil;
    if (lin.format == 0u) pso = pick(psos.bf16_gemm_m8_nax, psos.bf16_gemm_m16_nax, psos.bf16_gemm_m32_nax, psos.bf16_gemm_nax);
    else if (lin.format == 1u) pso = pick(psos.fp8_gemm_m8_nax, psos.fp8_gemm_m16_nax, psos.fp8_gemm_m32_nax, psos.fp8_gemm_nax);
    else if (lin.format == 2u) pso = pick(psos.q8_gemm_m8_nax, psos.q8_gemm_m16_nax, psos.q8_gemm_m32_nax, psos.q8_gemm_nax);
    else pso = pick(psos.q4_gemm_m8_nax, psos.q4_gemm_m16_nax, psos.q4_gemm_m32_nax, psos.q4_gemm_nax);
    bind_linear(pso);
    s.dispatch(
        MTLSizeMake((lin.out_dim + 63u) / 64u, (T + tm - 1u) / tm, 1u),
        MTLSizeMake(128u, 1u, 1u));
    return;
  }

  if (T <= 4u) {
    id<MTLComputePipelineState> pso = nil;
    if (lin.format == 0u) pso = (T == 1u) ? psos.bf16_gemv : psos.bf16_gemv_t4;
    else if (lin.format == 1u) pso = (T == 1u) ? psos.fp8_gemv : psos.fp8_gemv_t4;
    else if (lin.format == 2u) pso = (T == 1u) ? psos.q8_gemv : psos.q8_gemv_t4;
    else pso = (T == 1u) ? psos.q4_gemv : psos.q4_gemv_t4;
    bind_linear(pso);
    const bool bf16_t4 = (lin.format == 0u && T > 1u);
    const std::uint32_t rows_per_tg = bf16_t4 ? 16u : 8u;
    const std::uint32_t tg_threads = bf16_t4 ? 256u : 128u;
    s.dispatch(
        MTLSizeMake((lin.out_dim + rows_per_tg - 1u) / rows_per_tg, 1u, 1u),
        MTLSizeMake(tg_threads, 1u, 1u));
  } else {
    const bool skinny = (T <= 24u);
    id<MTLComputePipelineState> pso = nil;
    if (lin.format == 0u) pso = skinny ? psos.bf16_gemm_m8 : psos.bf16_gemm_mma;
    else if (lin.format == 1u) pso = skinny ? psos.fp8_gemm_m8 : psos.fp8_gemm_mma;
    else if (lin.format == 2u) pso = skinny ? psos.q8_gemm_m8 : psos.q8_gemm_mma;
    else pso = skinny ? psos.q4_gemm_m8 : psos.q4_gemm_mma;
    bind_linear(pso);
    const std::uint32_t bm = skinny ? 8u : 64u;
    s.dispatch(
        MTLSizeMake((lin.out_dim + 63u) / 64u, (T + bm - 1u) / bm, 1u),
        MTLSizeMake(128u, 1u, 1u));
  }
}

void m5_encode_lm_head_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    const M5GpuLinear& lm_head,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    id<MTLBuffer> out_ids,
    std::size_t out_ids_off,
    std::uint32_t T,
    std::uint32_t V_scan) {
  const std::uint32_t n_blocks = 256u;
  const std::uint32_t eff_v = std::min<std::uint32_t>(V_scan, lm_head.out_dim);
  const M5LmHeadArgmaxParamsHost lhp{T, eff_v, lm_head.in_dim, n_blocks};
  if (lm_head.format == kM5GpuLinearGgml) {
    m5_encode_ggml_lm_head_argmax(s, psos, x_buf, x_off, lm_head, blk_v, blk_i, T, eff_v, n_blocks);
  } else if (lm_head.format == 1u) {
    s.set_pipeline(psos.fp8_lm_head_argmax);
    s.set_buffer(mk_buf(x_buf, x_off), 0u);
    s.set_buffer(mk_buf(lm_head.w_buf, lm_head.w_off), 1u);
    s.set_buffer(mk_buf(lm_head.s_buf, lm_head.s_off), 2u);
    s.set_buffer(mk_buf(blk_v), 3u);
    s.set_buffer(mk_buf(blk_i), 4u);
    s.set_bytes(&lhp, sizeof(lhp), 5u);
  } else if (lm_head.format >= 2u) {
    const bool generic = (lm_head.format == kM5GpuLinearAffine);
    const std::uint32_t w_f16 = generic ? lm_head.meta : (lm_head.sb_is_f16 ? 1u : 0u);
    s.set_pipeline(
        generic ? psos.aff.lm_head_argmax
                : ((lm_head.format == 2u) ? psos.q8_lm_head_argmax : psos.q4_lm_head_argmax));
    s.set_buffer(mk_buf(x_buf, x_off), 0u);
    s.set_buffer(mk_buf(lm_head.w_buf, lm_head.w_off), 1u);
    s.set_buffer(mk_buf(lm_head.s_buf, lm_head.s_off), 2u);
    s.set_buffer(mk_buf(lm_head.b_buf, lm_head.b_off), 3u);
    s.set_buffer(mk_buf(blk_v), 4u);
    s.set_buffer(mk_buf(blk_i), 5u);
    s.set_bytes(&lhp, sizeof(lhp), 6u);
    s.set_bytes(&w_f16, sizeof(w_f16), 7u);
  } else {
    s.set_pipeline(psos.bf16_lm_head_argmax);
    s.set_buffer(mk_buf(x_buf, x_off), 0u);
    s.set_buffer(mk_buf(lm_head.w_buf, lm_head.w_off), 1u);
    s.set_buffer(mk_buf(blk_v), 2u);
    s.set_buffer(mk_buf(blk_i), 3u);
    s.set_bytes(&lhp, sizeof(lhp), 4u);
  }
  s.dispatch(MTLSizeMake(n_blocks, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
  s.barrier();

  const M5ArgmaxParamsHost ap{T, eff_v, n_blocks, 0u};
  s.set_pipeline(psos.argmax_s2);
  s.set_buffer(mk_buf(blk_v), 0u);
  s.set_buffer(mk_buf(blk_i), 1u);
  s.set_buffer(mk_buf(out_ids, out_ids_off), 2u);
  s.set_bytes(&ap, sizeof(ap), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();
}

}  // namespace oxil::metal
