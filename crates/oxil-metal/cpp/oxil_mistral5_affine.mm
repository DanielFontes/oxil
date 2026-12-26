// General MLX affine (2/3/4/5/6/8-bit, group_size 32/64/128) trunk linears and stacked
// `switch_mlp` experts for Mistral 5: weight resolution, PSOs and encoding.

#include "oxil_mistral5_runtime.hpp"
#include "oxil_qgemm.hpp"

#include "shaders/mistral5_moe_affine_linear.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

void check_affine_meta(std::uint32_t meta, std::uint32_t cols) {
  const std::uint32_t bits = meta & 15u;
  const std::uint32_t log2gs = (meta >> 4u) & 15u;
  if (bits < 2u || bits == 7u || bits > 8u || log2gs < 5u || log2gs > 7u || cols == 0u ||
      (cols % 64u) != 0u || (cols % (1u << log2gs)) != 0u) {
    throw std::runtime_error("oxil-metal m5: unsupported affine bits/group_size/in_dim");
  }
}

}  // namespace

M5MoePsos m5_moe_psos(
    const Mistral5PsoTable& p, std::uint8_t expert_format, int w1_code, int w2_code) {
  if (expert_format == kM5ExpertGgml) {
    const auto& tp1 = m5_ggml_type_psos(static_cast<std::uint32_t>(w1_code));
    const auto& tp2 = m5_ggml_type_psos(static_cast<std::uint32_t>(w2_code));
    return {tp1.moe_w1, tp2.moe_w2_par, tp1.moe_w1_dedup, tp2.moe_w2_dedup,
            tp1.moe_w1_grp, tp2.moe_w2_grp, tp1.moe_w1_grp_nax, tp2.moe_w2_grp_nax};
  }
  if (expert_format == kM5ExpertAffine) {
    return {p.aff.w1, p.aff.w2_par, p.aff.w1_dedup, p.aff.w2_dedup,
            p.aff.w1_grp, p.aff.w2_grp, nil, nil};
  }
  if (expert_format == 1u) {
    return {p.moe_w1_q3, p.moe_w2_q3_par, p.moe_w1_q3_dedup, p.moe_w2_q3_dedup,
            p.moe_w1_q3_grp, p.moe_w2_q3_grp, p.moe_w1_q3_grp_nax, p.moe_w2_q3_grp_nax};
  }
  return {p.moe_w1_mxfp4, p.moe_w2_mxfp4_par, p.moe_w1_mxfp4_dedup, p.moe_w2_mxfp4_dedup,
          p.moe_w1_mxfp4_grp, p.moe_w2_mxfp4_grp, p.moe_w1_mxfp4_grp_nax, p.moe_w2_mxfp4_grp_nax};
}

void m5_init_affine_psos(Mistral5PsoTable& tbl) {
  auto& ctx = OxilContext::instance();
  const std::string gen_src = build_mistral5_affine_generic_source();
  const std::string moe_src = build_mistral5_moe_affine_source();
  auto gen = [&](const char* key, const char* fn) {
    return ctx.get_pipeline(key, gen_src.c_str(), fn, 31u);
  };
  auto moe = [&](const char* key, const char* fn) {
    return ctx.get_pipeline(key, moe_src.c_str(), fn, 31u);
  };
  tbl.aff.gemm = gen("m5_aff_gen_gemm", "oxil_m5_aff_gen_gemm");
  tbl.aff.relu2 = gen("m5_aff_relu2", "oxil_m5_aff_relu2");
  tbl.aff.lm_head_argmax = gen("m5_aff_gen_lm_head_argmax", "oxil_m5_aff_gen_lm_head_argmax");
  tbl.aff.w1 = moe("m5_moe_w1_aff", "oxil_m5_moe_w1_aff");
  tbl.aff.w2_par = moe("m5_moe_w2_aff_par", "oxil_m5_moe_w2_aff_par");
  tbl.aff.w1_dedup = moe("m5_moe_w1_aff_dedup", "oxil_m5_moe_w1_aff_dedup");
  tbl.aff.w2_dedup = moe("m5_moe_w2_aff_dedup", "oxil_m5_moe_w2_aff_dedup");
  tbl.aff.w1_grp = moe("m5_moe_w1_aff_grp", "oxil_m5_moe_w1_aff_grp");
  tbl.aff.w2_grp = moe("m5_moe_w2_aff_grp", "oxil_m5_moe_w2_aff_grp");
}

void m5_encode_affine_qgemm(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const BufRef& x, const M5GpuLinear& lin,
    const BufRef& y, std::uint32_t T, bool apply_relu2, const void* relu2_params,
    std::size_t relu2_params_len) {
  // M3+ raw-BF16 paths (`qmv` for T<=2, `mma_wn4` for T=3..32, NAX/M64/A9-fine for T>=33) never
  // allocate from `arena`. Pinning `variant=1` on T=3..32 avoids `a9_reg` table16 and `nax_reg`
  // split-K scratch allocations against this non-resident dummy arena (prevents Apple9/M5 overflow).
  static OxilArena arena(OxilContext::instance().device(), 256u, 256u);
  auto ref = [](id<MTLBuffer> b, std::size_t off) {
    return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
  };
  const std::uint32_t variant = (T >= 3u && T <= 32u) ? 1u : 0u;
  encode_qgemm_impl(
      s, arena, x, ref(lin.w_buf, lin.w_off), ref(lin.s_buf, lin.s_off),
      ref(lin.b_buf, lin.b_off), y, T, lin.out_dim, lin.in_dim, lin.meta & 15u,
      1u << ((lin.meta >> 4u) & 15u), 0u, 0u, variant, nullptr, nullptr,
      lin.sb_is_f16 ? 2u : 0u, 0u, 0u, nullptr, 0u);
  if (apply_relu2) {
    s.barrier();
    s.set_pipeline(psos.aff.relu2);
    s.set_buffer(y, 0u);
    s.set_bytes(relu2_params, relu2_params_len, 1u);
    const std::size_t n = std::size_t(T) * lin.out_dim;
    s.dispatch(MTLSizeMake((n + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
}

M5GpuLinear m5_resolve_linear_any(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5LinearDesc& d,
    bool quantize_bf16_to_fp8,
    std::vector<id<MTLBuffer>>& used_bufs) {
  if ((d.format & kM5LinearGgmlFlag) != 0u) {
    return m5_resolve_ggml_linear(eng, dev, d, used_bufs);
  }
  if ((d.format & kM5LinearAffineFlag) == 0u) {
    return m5_resolve_linear(eng, dev, d, quantize_bf16_to_fp8, used_bufs);
  }
  M5GpuLinear out;
  out.out_dim = d.out_dim;
  out.in_dim = d.in_dim;
  out.format = kM5GpuLinearAffine;
  out.sb_is_f16 = d.sb_is_f16;
  out.meta = (d.format & 0xFFu) | (d.sb_is_f16 ? 0x100u : 0u);
  check_affine_meta(out.meta, d.in_dim);
  const std::size_t N = d.out_dim;
  const std::size_t w_bytes = N * (std::size_t(d.in_dim) * (out.meta & 15u) / 8u);
  const std::size_t sb_bytes = N * (d.in_dim >> ((out.meta >> 4u) & 15u)) * 2u;
  // Raw-byte dtype: `m5_resolve_buf_ref` bounds-checks, aligns small tensors and maps zero-copy.
  auto resolve = [&](std::uint32_t shard, std::uint64_t off, std::size_t len) {
    return m5_resolve_buf_ref(eng, dev, M5TensorRef{shard, off, 3u}, len, used_bufs);
  };
  const M5BufRef w = resolve(d.w_shard, d.w_offset, w_bytes);
  const M5BufRef sc = resolve(d.s_shard, d.s_offset, sb_bytes);
  const M5BufRef bi = resolve(d.b_shard, d.b_offset, sb_bytes);
  out.w_buf = w.buf;
  out.w_off = w.off;
  out.s_buf = sc.buf;
  out.s_off = sc.off;
  out.b_buf = bi.buf;
  out.b_off = bi.off;
  return out;
}

id<MTLBuffer> m5_build_affine_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5ExpertDesc>& experts,
    std::uint32_t expert_meta,
    std::vector<id<MTLBuffer>>& used_bufs) {
  if (experts.size() != eng.moe_num_experts) {
    throw std::runtime_error("oxil-metal m5: affine expert count mismatch");
  }
  const std::uint32_t lat = eng.moe_latent_dim;
  const std::uint32_t inter = eng.moe_inter_dim;
  const std::uint32_t m1 = expert_meta & 0xFFFFu;
  const std::uint32_t m2 = expert_meta >> 16u;
  check_affine_meta(m1, lat);
  check_affine_meta(m2, inter);
  struct GpuAffine { std::uint64_t w1, s1, b1, w2, s2, b2; std::uint32_t meta1, meta2; };
  const std::size_t bytes = experts.size() * sizeof(GpuAffine);
  id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal m5: affine expert ptrs alloc failed");
  auto* dst = static_cast<GpuAffine*>(buf.contents);
  const std::size_t w1_b = std::size_t(inter) * (std::size_t(lat) * (m1 & 15u) / 8u);
  const std::size_t w2_b = std::size_t(lat) * (std::size_t(inter) * (m2 & 15u) / 8u);
  const std::size_t sb1 = std::size_t(inter) * (lat >> ((m1 >> 4u) & 15u)) * 2u;
  const std::size_t sb2 = std::size_t(lat) * (inter >> ((m2 >> 4u) & 15u)) * 2u;
  auto addr = [&](std::uint32_t shard, std::uint64_t off, std::size_t len) {
    return m5_resolve_nocopy_gpu_addr(eng, dev, shard, off, len, used_bufs);
  };
  for (std::size_t i = 0; i < experts.size(); ++i) {
    const auto& e = experts[i];
    dst[i] = GpuAffine{
        addr(e.w1_shard, e.w1_off, w1_b), addr(e.s1_shard, e.s1_off, sb1),
        addr(e.b1_shard, e.b1_off, sb1),  addr(e.w2_shard, e.w2_off, w2_b),
        addr(e.s2_shard, e.s2_off, sb2),  addr(e.b2_shard, e.b2_off, sb2),
        m1, m2};
  }
  eng.owned_weight_bytes += bytes;
  used_bufs.push_back(buf);
  return buf;
}

}  // namespace oxil::metal
