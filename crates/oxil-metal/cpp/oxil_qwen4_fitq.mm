#import "oxil_qwen4.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#import "shaders/qwen4_fitq_linear.hpp"
#import "shaders/qwen4_fitq_moe.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

struct Q4FitqRotParams {
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t top_k_div;
  std::uint32_t pad;
};

struct Q4FitqQmvParams {
  std::uint32_t N;
  std::uint32_t K;
  std::uint32_t S;
  std::uint32_t M;
  std::uint32_t prefix_rows;
  std::uint32_t tail_start;
  std::int32_t rot_out;
  std::uint32_t has_osign;
};

struct Q4FitqEmbedParams {
  std::uint32_t tok_ids[32];
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t HC;
  std::uint32_t rows;
  std::uint32_t row_words;
  std::uint32_t code_id;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

struct Q4FitqMoeRouteParams {
  std::uint32_t L;
  std::uint32_t NE;
  std::uint32_t TOPK;
  std::uint32_t norm_topk;
  std::uint32_t has_packed_sg;
  std::uint32_t H;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

struct Q4FitqMoeExecParams {
  std::uint32_t K;
  std::uint32_t N_OUT;
  std::uint32_t TOPK;
  std::int32_t rot_out;
  std::uint32_t BLK;
  std::uint32_t pad0;
  std::uint32_t pad1;
  std::uint32_t pad2;
};

inline std::uint64_t hash_fitq_tag(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  return h;
}

id<MTLComputePipelineState> get_fitq_rot_pso(
    const char* fn, bool x_is_f16, std::uint32_t rot_in, bool has_isign) {
  const std::uint64_t salt = (x_is_f16 ? 1ULL : 0ULL)
      | (has_isign ? 2ULL : 0ULL)
      | (static_cast<std::uint64_t>(rot_in) << 4u)
      | 0x7100000000000000ULL;
  const std::uint64_t h = hash_fitq_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4frot_") + fn + (x_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + "_r" + std::to_string(rot_in) + (has_isign ? "_s1" : "_s0");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_fitq_rot_source(bf16, x_is_f16, static_cast<int>(rot_in), has_isign);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_fitq_qmv_pso(
    bool out_is_f16, std::uint32_t code, std::uint32_t l_tile, bool direct_out) {
  const std::uint64_t salt = (out_is_f16 ? 1ULL : 0ULL)
      | (direct_out ? 2ULL : 0ULL)
      | (static_cast<std::uint64_t>(code) << 4u)
      | (static_cast<std::uint64_t>(l_tile) << 12u)
      | 0x7200000000000000ULL;
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(salt);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4fqmv2_") + (out_is_f16 ? "f16" : (bf16 ? "bf9" : "bf7"))
      + "_c" + std::to_string(code) + "_l" + std::to_string(l_tile)
      + (direct_out ? "_d1" : "_d0");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_fitq_qmv_source(
        bf16, out_is_f16, static_cast<int>(code), static_cast<int>(l_tile), direct_out);
    pso = ctx.get_pipeline(key, src.c_str(), "oxil_q4_fitq_trellis_qmv", lv);
  }
  tl_cache.emplace(salt, pso);
  return pso;
}

id<MTLComputePipelineState> get_fitq_moe_route_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_fitq_tag(fn, act_is_f16 ? 0x741ULL : 0x740ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4fmr3_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_fitq_moe_route_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_fitq_moe_exec_pso(
    const char* fn, bool act_is_f16, bool is_mixed, std::uint32_t code,
    bool shared_isign, bool has_osign, int max_cnt) {
  const std::uint32_t eff_code = is_mixed ? 0u : code;
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (is_mixed ? 2ULL : 0ULL)
      | (shared_isign ? 4ULL : 0ULL)
      | (has_osign ? 8ULL : 0ULL)
      | (static_cast<std::uint64_t>(eff_code) << 8u)
      | (static_cast<std::uint64_t>(max_cnt) << 16u)
      | 0x7500000000000000ULL;
  const std::uint64_t h = hash_fitq_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4fme3_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + (is_mixed ? "_mx" : ("_c" + std::to_string(eff_code)))
      + (shared_isign ? "_si1" : "_si0")
      + (has_osign ? "_so1" : "_so0")
      + "_m" + std::to_string(max_cnt);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_fitq_moe_exec_source(
        bf16, act_is_f16, is_mixed, static_cast<int>(eff_code), shared_isign, has_osign, max_cnt);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

inline bool is_valid_fitq_rot_in(std::uint32_t r) noexcept {
  return r == 1u || r == 16u || r == 32u || r == 64u || r == 128u ||
         r == 256u || r == 512u || r == 1024u || r == 2048u || r == 4096u;
}

inline bool is_valid_fitq_rot_out(std::uint32_t r) noexcept {
  return r == 1u || r == 16u || r == 32u || r == 64u || r == 128u;
}

void validate_fitq_dims(
    std::uint32_t n, std::uint32_t k, std::uint32_t rot_in, std::uint32_t rot_out,
    bool trellis, std::uint32_t code_id, bool is_mixed) {
  if (n == 0u || k == 0u || !is_valid_fitq_rot_in(rot_in) || !is_valid_fitq_rot_out(rot_out) ||
      (k % rot_in) != 0u || (n % rot_out) != 0u) {
    throw std::invalid_argument("oxil-metal fitq invalid rotation or matrix dimensions");
  }
  if (trellis && ((!is_mixed && code_id > 7u) || (n % 16u) != 0u || (k % 16u) != 0u)) {
    throw std::invalid_argument("oxil-metal fitq trellis requires code_id<=7 and 16-aligned N,K");
  }
}

}  // namespace

id<MTLComputePipelineState> get_fitq_aux_pso(const char* fn, bool out_is_f16) {
  const std::uint64_t h = hash_fitq_tag(fn, out_is_f16 ? 0x731ULL : 0x730ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4faux3_") + fn + (out_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_fitq_aux_source(bf16, out_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

std::uint32_t fitq_trellis_split_k(std::uint32_t n_rows, std::uint32_t k_cols) {
  const std::uint32_t n_tr = n_rows / 16u;
  const std::uint32_t k_cg = ((k_cols / 16u) + 31u) / 32u;
  if (k_cg <= 1u || n_tr >= 256u) return 1u;
  std::uint32_t s = (n_tr < 32u) ? 8u : ((n_tr < 128u) ? 4u : 2u);
  while (s > k_cg) s >>= 1u;
  return (s < 1u) ? 1u : s;
}

bool oxil_metal_fitq_selftest() {
  for (bool f16 : {false, true}) {
    if (!get_fitq_rot_pso("oxil_q4_fitq_rotate_in", f16, 128u, true)) return false;
    if (!get_fitq_rot_pso("oxil_q4_fitq_rotate_pairs", f16, 128u, true)) return false;
    if (!get_fitq_qmv_pso(f16, 1u, 1u, false)) return false;
    if (!get_fitq_qmv_pso(f16, 2u, 4u, true)) return false;
    if (!get_fitq_qmv_pso(f16, 4u, 4u, false)) return false;
    if (!get_fitq_qmv_pso(f16, 6u, 4u, true)) return false;
    if (!get_fitq_aux_pso("oxil_q4_fitq_epilogue_fwht", f16)) return false;
    if (!get_fitq_aux_pso("oxil_q4_fitq_plain8_qmv", f16)) return false;
    if (!get_fitq_aux_pso("oxil_q4_fitq_embed_int8row", f16)) return false;
    if (!get_fitq_aux_pso("oxil_q4_fitq_embed_packedrow", f16)) return false;
    if (!get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16)) return false;
    if (!get_fitq_moe_route_pso("oxil_q4_fitq_moe_topk_dedup", f16)) return false;
    if (!get_fitq_moe_route_pso("oxil_q4_fitq_moe_combine", f16)) return false;
    if (!get_fitq_moe_exec_pso("oxil_q4_fitq_moe_gu_swiglu", f16, false, 1u, true, true, 8)) return false;
    if (!get_fitq_moe_exec_pso("oxil_q4_fitq_moe_down", f16, true, 0u, false, true, 8)) return false;
  }
  return true;
}

void encode_q4_fitq_linear(
    OxilCommandStream& stream,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const BufRef& x_rot,
    const BufRef& partial,
    bool x_is_f16,
    bool y_is_f16,
    std::uint32_t out_n_override,
    std::uint32_t prefix_rows,
    std::uint32_t tail_start) {
  const std::uint32_t n = (out_n_override > 0u) ? out_n_override : lin.out_features;
  const std::uint32_t k = lin.in_features;
  const std::uint32_t rot_in = (lin.rot_in == 0u) ? 1u : lin.rot_in;
  const std::uint32_t rot_out = (lin.rot_out == 0u) ? 1u : lin.rot_out;
  validate_fitq_dims(n, k, rot_in, rot_out, lin.kind == 2u, lin.code_id, false);
  const bool has_isign = (lin.isign_buf != 0ULL && rot_in > 1u);
  const bool has_osign = (lin.osign_buf != 0ULL && rot_out > 1u);
  const BufRef w_ref{lin.w_buf, lin.w_off, 0};
  const BufRef rs_ref{lin.rscale_buf, lin.rscale_off, 0};
  const BufRef is_ref = has_isign ? BufRef{lin.isign_buf, lin.isign_off, 0} : w_ref;
  const BufRef os_ref = has_osign ? BufRef{lin.osign_buf, lin.osign_off, 0} : w_ref;

  // 1. Input Hadamard rotation (`OxilActT [m, k]` -> `half [m, k]`).
  Q4FitqRotParams rp{m, k, 0u, 0u};
  stream.set_pipeline(get_fitq_rot_pso("oxil_q4_fitq_rotate_in", x_is_f16, rot_in, has_isign));
  stream.set_buffer(x, 0);
  stream.set_buffer(is_ref, 1);
  stream.set_buffer(x_rot, 2);
  stream.set_bytes(&rp, sizeof(rp), 3);
  stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  if (lin.kind == 2u) {
    // 2a. Trellis QMV (+ optional deterministic split-K + FWHT epilogue).
    // `l_tile = 4` across all trellis codes (`t2..t6`): halves DRAM weight passes on `t3.5..t6`
    // (`oQ4h` / `FITQ-4.00bpw`) at `L = 8` with 0-ULP identical per-token FP32 summation order.
    const std::uint32_t S = fitq_trellis_split_k(n, k);
    const bool direct = (S == 1u && rot_out == 1u);
    const std::uint32_t l_tile = std::min<std::uint32_t>(m, 4u);
    const std::uint32_t z_tiles = S * ((m + l_tile - 1u) / l_tile);
    Q4FitqQmvParams qp{
        n, k, S, m, prefix_rows, tail_start, static_cast<std::int32_t>(rot_out),
        has_osign ? 1u : 0u};
    stream.set_pipeline(get_fitq_qmv_pso(y_is_f16, lin.code_id, l_tile, direct));
    stream.set_buffer(x_rot, 0);
    stream.set_buffer(w_ref, 1);
    stream.set_buffer(rs_ref, 2);
    stream.set_buffer(direct ? y : partial, 3);
    stream.set_bytes(&qp, sizeof(qp), 4);
    stream.dispatch(MTLSizeMake(1, n >> 4u, z_tiles), MTLSizeMake(128, 1, 1));
    if (!direct) {
      stream.barrier();
      stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_epilogue_fwht", y_is_f16));
      stream.set_buffer(partial, 0);
      stream.set_buffer(rs_ref, 1);
      stream.set_buffer(os_ref, 2);
      stream.set_buffer(y, 3);
      stream.set_bytes(&qp, sizeof(qp), 4);
      stream.dispatch(MTLSizeMake(1, (n + 127u) / 128u, m), MTLSizeMake(32, 1, 1));
    }
  } else {
    // 2b. Plain8 QMV (+ optional FWHT epilogue).
    const bool direct = (rot_out == 1u);
    Q4FitqQmvParams qp{
        n, k, 1u, m, prefix_rows, tail_start, static_cast<std::int32_t>(rot_out),
        direct ? 1u : 0u};
    stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_plain8_qmv", y_is_f16));
    stream.set_buffer(x_rot, 0);
    stream.set_buffer(w_ref, 1);
    stream.set_buffer(rs_ref, 2);
    stream.set_buffer(direct ? y : partial, 3);
    stream.set_bytes(&qp, sizeof(qp), 4);
    stream.dispatch(MTLSizeMake(1, (n + 3u) / 4u, (m + 3u) / 4u), MTLSizeMake(128, 1, 1));
    if (!direct) {
      stream.barrier();
      qp.has_osign = has_osign ? 1u : 0u;
      stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_epilogue_fwht", y_is_f16));
      stream.set_buffer(partial, 0);
      stream.set_buffer(rs_ref, 1);
      stream.set_buffer(os_ref, 2);
      stream.set_buffer(y, 3);
      stream.set_bytes(&qp, sizeof(qp), 4);
      stream.dispatch(MTLSizeMake(1, (n + 127u) / 128u, m), MTLSizeMake(32, 1, 1));
    }
  }
}

void encode_q4_fitq_embed(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const std::uint32_t* tok_ids,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& dst,
    bool out_is_f16) {
  if (emb.kind == 5u && (emb.code_id > 7u || emb.row_words == 0u || (H % 32u) != 0u)) {
    throw std::invalid_argument("oxil-metal fitq packedrow embed requires code_id<=7, row_words>0, H%32==0");
  }
  Q4FitqEmbedParams ep{};
  const std::uint32_t n_copy = std::min<std::uint32_t>(L, 32u);
  for (std::uint32_t i = 0; i < n_copy; ++i) ep.tok_ids[i] = tok_ids[i];
  ep.L = L;
  ep.H = H;
  ep.HC = HC;
  ep.rows = emb.out_features;
  ep.row_words = emb.row_words;
  ep.code_id = emb.code_id;
  const char* fn = (emb.kind == 4u) ? "oxil_q4_fitq_embed_int8row" : "oxil_q4_fitq_embed_packedrow";
  stream.set_pipeline(get_fitq_aux_pso(fn, out_is_f16));
  stream.set_buffer(BufRef{emb.w_buf, emb.w_off, 0}, 0);
  stream.set_buffer(BufRef{emb.rscale_buf, emb.rscale_off, 0}, 1);
  stream.set_buffer(dst, 2);
  stream.set_bytes(&ep, sizeof(ep), 3);
  stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(256, 1, 1));
}

void encode_q4_fitq_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L) {
  const auto& m = ly.moe;
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t NI = m.intermediate_size;
  const std::uint32_t P = L * m.top_k;
  const bool f16 = plan.act_is_f16;

  // 1. Router (+ optional unpacked shared expert gate).
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
  const bool r_non_fitq = (m.router.kind <= 1u);
  const bool sg_non_fitq = m.has_packed_sg || (m.sh_gate.kind <= 1u);
  const bool overlap_sh = (m.sh_gate_up.kind <= 1u && m.sh_down.kind <= 1u);
  const std::uint32_t sh_gu_fl = (f16 ? 5u : 0u) | (m.sh_gate_up.is_f16 ? 2u : 0u);
  const std::uint32_t sh_dn_fl = (f16 ? 5u : 0u) | (m.sh_down.is_f16 ? 2u : 0u);
  const bool sh_gu_pre = overlap_sh && qgemm_needs_prescale(
      stream.using_metal4(), L, m.sh_gate_up.out_features, m.sh_gate_up.in_features,
      m.sh_gate_up.bits, m.sh_gate_up.group_size, 0u, sh_gu_fl, m.sh_gate_up.w_off);
  const bool sh_dn_pre = overlap_sh && (qgemm_needs_prescale(
      stream.using_metal4(), L, m.sh_down.out_features, m.sh_down.in_features,
      m.sh_down.bits, m.sh_down.group_size, 0u, sh_dn_fl, m.sh_down.w_off) ||
      (m.sh_down.bits > 0u && qgemm_wants_a9_table16(L) &&
       qgemm_a9_reg_eligible(L, m.sh_down.in_features, m.sh_down.bits, m.sh_down.group_size, m.sh_down.w_off)));
  const bool prescale_r = (!bf16_hw
      && ((r_non_fitq && (m.router.bits == 0u || L >= 3u))
          || (!m.has_packed_sg && sg_non_fitq && (m.sh_gate.bits == 0u || L >= 3u)))) || sh_gu_pre;
  const auto lin_wants_t16 = [&](const DFlashLinearDesc& lin) noexcept {
    return lin.kind == 1u && lin.bits > 0u &&
        qgemm_a9_reg_eligible(L, lin.in_features, lin.bits, lin.group_size, lin.w_off);
  };
  const bool t16_r = !prescale_r && qgemm_wants_a9_table16(L) && (H % 64u) == 0u &&
      ((r_non_fitq && lin_wants_t16(m.router)) ||
       (!m.has_packed_sg && sg_non_fitq && lin_wants_t16(m.sh_gate)) ||
       (overlap_sh && lin_wants_t16(m.sh_gate_up)));
  if (prescale_r) {
    encode_prescale_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
    stream.barrier();
  } else if (t16_r) {
    encode_table16_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
    stream.barrier();
  }
  const bool reuse_r = prescale_r || t16_r;
  encode_q4_linear(stream, arena, m.router, sc.mixed_in, sc.moe_rlogits, L, sc, f16, f16, reuse_r && r_non_fitq);
  if (!m.has_packed_sg) {
    if (!r_non_fitq) stream.barrier();
    encode_q4_linear(stream, arena, m.sh_gate, sc.mixed_in, sc.moe_sh_in, L, sc, f16, f16, reuse_r && sg_non_fitq);
  }
  stream.barrier();

  // 2. Stage 1: Exact FP32 softmax + deterministic lowest-index top-k + unique-expert schedule.
  Q4FitqMoeRouteParams rp{
      L, m.num_experts, m.top_k, m.norm_topk_prob ? 1u : 0u,
      m.has_packed_sg ? 1u : 0u, H, 0u, 0u};
  stream.set_pipeline(get_fitq_moe_route_pso("oxil_q4_fitq_moe_topk_dedup", f16));
  stream.set_buffer(sc.moe_rlogits, 0);
  stream.set_buffer(sc.moe_sh_in, 1);
  stream.set_buffer(sc.fitq_moe_idx, 2);
  stream.set_buffer(sc.fitq_moe_scores, 3);
  stream.set_buffer(sc.fitq_moe_uexp, 4);
  stream.set_buffer(sc.fitq_moe_ucnt, 5);
  stream.set_buffer(sc.fitq_moe_upairs, 6);
  stream.set_buffer(sc.fitq_moe_sh_gate, 7);
  stream.set_bytes(&rp, sizeof(rp), 8);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
  const std::uint32_t sh_ni = m.sh_gate_up.out_features / 2u;
  if (overlap_sh) {
    encode_q4_linear(stream, arena, m.sh_gate_up, sc.mixed_in, sc.fitq_moe_sh_gu, L, sc, f16, f16, reuse_r);
  }
  stream.barrier();

  // 3. Fallback serialized shared expert MLP when shared expert itself uses FITQ scratch buffers.
  if (!overlap_sh) {
    encode_q4_linear(stream, arena, m.sh_gate_up, sc.mixed_in, sc.fitq_moe_sh_gu, L, sc, f16, f16, false);
    stream.barrier();
    stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16));
    stream.set_buffer(sc.fitq_moe_sh_gu, 0);
    stream.set_buffer(sc.fitq_moe_sh_act, 1);
    stream.set_bytes(&sh_ni, sizeof(sh_ni), 2);
    stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    encode_q4_linear(stream, arena, m.sh_down, sc.fitq_moe_sh_act, sc.fitq_moe_sh_out, L, sc, f16, f16, false);
    stream.barrier();
  }

  // 4. Routed `gate_up` input rotation + deduplicated `gate_up + FWHT + osign + SwiGLU`.
  const auto& gu = m.rt_gate_up;
  const std::uint32_t gu_rot_in = (gu.rot_in == 0u) ? 1u : gu.rot_in;
  const std::uint32_t gu_rot_out = (gu.rot_out == 0u) ? 1u : gu.rot_out;
  validate_fitq_dims(NI, H, gu_rot_in, gu_rot_out, true, gu.code_id, gu.is_mixed);
  const bool gu_has_is = (gu.isign_buf != 0ULL && gu_rot_in > 1u);
  const bool gu_has_os = (gu.osign_buf != 0ULL && gu_rot_out > 1u);
  const bool gu_shared_eff = gu.shared_isign || !gu_has_is;
  const BufRef gu_w{gu.w_buf, gu.w_off, 0};
  const BufRef gu_rs{gu.rscale_buf, gu.rscale_off, 0};
  const BufRef gu_is = gu_has_is ? BufRef{gu.isign_buf, gu.isign_off, 0} : gu_w;
  const BufRef gu_os = gu_has_os ? BufRef{gu.osign_buf, gu.osign_off, 0} : gu_w;
  const BufRef gu_ec = gu.is_mixed ? BufRef{gu.expert_codes_buf, gu.expert_codes_off, 0} : gu_w;
  const BufRef gu_wo = gu.is_mixed ? BufRef{gu.word_offsets_buf, gu.word_offsets_off, 0} : gu_w;

  if (gu_shared_eff) {
    Q4FitqRotParams gr{L, H, 0u, 0u};
    stream.set_pipeline(get_fitq_rot_pso("oxil_q4_fitq_rotate_in", f16, gu_rot_in, gu_has_is));
    stream.set_buffer(sc.mixed_in, 0);
    stream.set_buffer(gu_is, 1);
    stream.set_buffer(sc.fitq_x_rot, 2);
    stream.set_bytes(&gr, sizeof(gr), 3);
    stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(256, 1, 1));
  } else {
    Q4FitqRotParams gr{P, H, m.top_k, 0u};
    stream.set_pipeline(get_fitq_rot_pso("oxil_q4_fitq_rotate_pairs", f16, gu_rot_in, gu_has_is));
    stream.set_buffer(sc.mixed_in, 0);
    stream.set_buffer(sc.fitq_moe_idx, 1);
    stream.set_buffer(gu_is, 2);
    stream.set_buffer(sc.fitq_x_rot, 3);
    stream.set_bytes(&gr, sizeof(gr), 4);
    stream.dispatch(MTLSizeMake(1, P, 1), MTLSizeMake(256, 1, 1));
  }
  if (overlap_sh) {
    stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16));
    stream.set_buffer(sc.fitq_moe_sh_gu, 0);
    stream.set_buffer(sc.fitq_moe_sh_act, 1);
    stream.set_bytes(&sh_ni, sizeof(sh_ni), 2);
    stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  }
  stream.barrier();

  const int max_cnt = (L == 1u) ? 1 : ((L <= 8u) ? 8 : 16);
  const std::uint32_t gu_blk = std::max<std::uint32_t>(gu_rot_out, 16u);
  const std::uint32_t gu_n_blks = NI / gu_blk;
  Q4FitqMoeExecParams gup{H, NI, m.top_k, static_cast<std::int32_t>(gu_rot_out), gu_blk, 0u, 0u, 0u};
  stream.set_pipeline(get_fitq_moe_exec_pso(
      "oxil_q4_fitq_moe_gu_swiglu", f16, gu.is_mixed, gu.code_id, gu_shared_eff, gu_has_os, max_cnt));
  stream.set_buffer(sc.fitq_x_rot, 0);
  stream.set_buffer(sc.fitq_moe_uexp, 1);
  stream.set_buffer(sc.fitq_moe_ucnt, 2);
  stream.set_buffer(sc.fitq_moe_upairs, 3);
  stream.set_buffer(gu_w, 4);
  stream.set_buffer(gu_rs, 5);
  stream.set_buffer(gu_os, 6);
  stream.set_buffer(gu_ec, 7);
  stream.set_buffer(gu_wo, 8);
  stream.set_buffer(sc.moe_act, 9);
  stream.set_bytes(&gup, sizeof(gup), 10);
  stream.dispatch(MTLSizeMake(1, gu_n_blks, P), MTLSizeMake(256, 1, 1));
  stream.barrier();

  // 5. Routed `down` input rotation + deduplicated `down + FWHT + osign`.
  const auto& dn = m.rt_down;
  const std::uint32_t dn_rot_in = (dn.rot_in == 0u) ? 1u : dn.rot_in;
  const std::uint32_t dn_rot_out = (dn.rot_out == 0u) ? 1u : dn.rot_out;
  validate_fitq_dims(H, NI, dn_rot_in, dn_rot_out, true, dn.code_id, dn.is_mixed);
  const bool dn_has_is = (dn.isign_buf != 0ULL && dn_rot_in > 1u);
  const bool dn_has_os = (dn.osign_buf != 0ULL && dn_rot_out > 1u);
  const bool dn_shared_eff = dn.shared_isign || !dn_has_is;
  const BufRef dn_w{dn.w_buf, dn.w_off, 0};
  const BufRef dn_rs{dn.rscale_buf, dn.rscale_off, 0};
  const BufRef dn_is = dn_has_is ? BufRef{dn.isign_buf, dn.isign_off, 0} : dn_w;
  const BufRef dn_os = dn_has_os ? BufRef{dn.osign_buf, dn.osign_off, 0} : dn_w;
  const BufRef dn_ec = dn.is_mixed ? BufRef{dn.expert_codes_buf, dn.expert_codes_off, 0} : dn_w;
  const BufRef dn_wo = dn.is_mixed ? BufRef{dn.word_offsets_buf, dn.word_offsets_off, 0} : dn_w;

  if (dn_shared_eff) {
    Q4FitqRotParams dr{P, NI, 0u, 0u};
    stream.set_pipeline(get_fitq_rot_pso("oxil_q4_fitq_rotate_in", f16, dn_rot_in, dn_has_is));
    stream.set_buffer(sc.moe_act, 0);
    stream.set_buffer(dn_is, 1);
    stream.set_buffer(sc.fitq_moe_act_rot, 2);
    stream.set_bytes(&dr, sizeof(dr), 3);
    stream.dispatch(MTLSizeMake(1, P, 1), MTLSizeMake(256, 1, 1));
  } else {
    Q4FitqRotParams dr{P, NI, 0u, 0u};
    stream.set_pipeline(get_fitq_rot_pso("oxil_q4_fitq_rotate_pairs", f16, dn_rot_in, dn_has_is));
    stream.set_buffer(sc.moe_act, 0);
    stream.set_buffer(sc.fitq_moe_idx, 1);
    stream.set_buffer(dn_is, 2);
    stream.set_buffer(sc.fitq_moe_act_rot, 3);
    stream.set_bytes(&dr, sizeof(dr), 4);
    stream.dispatch(MTLSizeMake(1, P, 1), MTLSizeMake(256, 1, 1));
  }
  stream.barrier();

  const std::uint32_t dn_blk = std::max<std::uint32_t>(dn_rot_out, 16u);
  const std::uint32_t dn_n_blks = H / dn_blk;
  Q4FitqMoeExecParams dnp{NI, H, m.top_k, static_cast<std::int32_t>(dn_rot_out), dn_blk, 0u, 0u, 0u};
  stream.set_pipeline(get_fitq_moe_exec_pso(
      "oxil_q4_fitq_moe_down", f16, dn.is_mixed, dn.code_id, false, dn_has_os, max_cnt));
  stream.set_buffer(sc.fitq_moe_act_rot, 0);
  stream.set_buffer(sc.fitq_moe_uexp, 1);
  stream.set_buffer(sc.fitq_moe_ucnt, 2);
  stream.set_buffer(sc.fitq_moe_upairs, 3);
  stream.set_buffer(dn_w, 4);
  stream.set_buffer(dn_rs, 5);
  stream.set_buffer(dn_os, 6);
  stream.set_buffer(dn_ec, 7);
  stream.set_buffer(dn_wo, 8);
  stream.set_buffer(sc.fitq_moe_down, 9);
  stream.set_bytes(&dnp, sizeof(dnp), 10);
  stream.dispatch(MTLSizeMake(1, dn_n_blks, P), MTLSizeMake(256, 1, 1));
  if (overlap_sh && !sh_dn_pre) {
    encode_q4_linear(stream, arena, m.sh_down, sc.fitq_moe_sh_act, sc.fitq_moe_sh_out, L, sc, f16, f16, false);
  }
  stream.barrier();
  if (overlap_sh && sh_dn_pre) {
    encode_q4_linear(stream, arena, m.sh_down, sc.fitq_moe_sh_act, sc.fitq_moe_sh_out, L, sc, f16, f16, false);
    stream.barrier();
  }

  // 6. Stage 6: Deterministic fixed-slot-order combine + shared expert merge -> `sc.mlp_out`.
  stream.set_pipeline(get_fitq_moe_route_pso("oxil_q4_fitq_moe_combine", f16));
  stream.set_buffer(sc.fitq_moe_down, 0);
  stream.set_buffer(sc.fitq_moe_scores, 1);
  stream.set_buffer(sc.fitq_moe_sh_out, 2);
  stream.set_buffer(sc.fitq_moe_sh_gate, 3);
  stream.set_buffer(sc.mlp_out, 4);
  stream.set_bytes(&rp, sizeof(rp), 5);
  stream.dispatch(MTLSizeMake((H + 1023u) / 1024u, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

}  // namespace oxil::metal
