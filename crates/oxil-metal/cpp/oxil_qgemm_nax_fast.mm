#import "oxil_qgemm.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/qgemm_m4_nax_fast.hpp"
#import "shaders/qgemm_m4_nax_fused.hpp"

#include <cstdlib>
#include <string>

namespace oxil::metal {

namespace {

int fast_bits_idx(std::uint32_t bits) noexcept {
  switch (bits) {
    case 4u: return 0;
    case 5u: return 1;
    case 6u: return 2;
    case 8u: return 3;
    default: return -1;
  }
}

bool nax_fast_disabled() noexcept {
  static const bool kNo = []() {
    const char* v = std::getenv("OXIL_NO_NAX_FAST");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
  }();
  return kNo;
}

id<MTLComputePipelineState> get_nax_fast_pso(
    std::uint32_t bits, bool x_f16, std::uint32_t tier) {
  const int bi = fast_bits_idx(bits);
  if (bi < 0) return nil;
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_cache[4][2][4] = {};
  id<MTLComputePipelineState> pso = s_cache[bi][x_f16 ? 1 : 0][tier];
  if (!pso) {
    const char* suf = (tier == 0u) ? "_occ16"
        : ((tier == 1u) ? "_m32_n32" : ((tier == 2u) ? "_m64_n32" : "_m128_n64"));
    const std::string fn = "oxil_qgemm_q" + std::to_string(bits) +
        (x_f16 ? "_f16_nax" : "_nax") + suf;
    pso = OxilContext::instance().get_pipeline(fn + "_v5", kQgemmM4NaxFastSource, fn.c_str(), 40u);
    s_cache[bi][x_f16 ? 1 : 0][tier] = pso;
  }
  return pso;
}

id<MTLComputePipelineState> get_nax_swiglu_fast_pso(std::uint32_t bits, bool is_m64) {
  const int bi = fast_bits_idx(bits);
  if (bi < 0) return nil;
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_cache[4][2] = {};
  id<MTLComputePipelineState> pso = s_cache[bi][is_m64 ? 1 : 0];
  if (!pso) {
    const std::string fn = "oxil_qgemm_q" + std::to_string(bits) + "_nax_swiglu" +
        (is_m64 ? "_m64_n32" : "_occ16");
    pso = OxilContext::instance().get_pipeline(fn + "_v3", kQgemmM4NaxFusedSource, fn.c_str(), 40u);
    s_cache[bi][is_m64 ? 1 : 0] = pso;
  }
  return pso;
}

id<MTLComputePipelineState> get_nax_argmax_fast_pso(std::uint32_t bits, bool is_m64) {
  const int bi = fast_bits_idx(bits);
  if (bi < 0) return nil;
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_cache[4][2] = {};
  id<MTLComputePipelineState> pso = s_cache[bi][is_m64 ? 1 : 0];
  if (!pso) {
    const std::string fn = "oxil_lm_head_argmax_q" + std::to_string(bits) +
        (is_m64 ? "_nax_fast_m64" : "_nax_fast_m16");
    pso = OxilContext::instance().get_pipeline(fn + "_v2", kQgemmM4NaxFusedSource, fn.c_str(), 40u);
    s_cache[bi][is_m64 ? 1 : 0] = pso;
  }
  return pso;
}

id<MTLComputePipelineState> get_nax_multi4_occ16_pso() {
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_pso = nil;
  if (!s_pso) {
    s_pso = OxilContext::instance().get_pipeline(
        "oxil_qgemm_q4_multi4_occ16_v2", kQgemmM4NaxFusedSource, "oxil_qgemm_q4_multi4_occ16", 40u);
  }
  return s_pso;
}

struct alignas(16) Multi4Occ16Params {
  std::uint32_t M, K, group_size, flags;
  std::uint32_t N[4];
  std::uint32_t tile_end[4];
};

}  // namespace

bool try_encode_qgemm_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params) {
  if (nax_fast_disabled() || !stream.using_metal4() || !OxilContext::instance().caps().has_metal4_nax) {
    return false;
  }
  const int bi = fast_bits_idx(params.bits);
  if (bi < 0) return false;
  const bool x_f16 = ((params.flags & 1u) != 0u);
  if (x_f16 && params.bits != 4u && params.bits != 8u) return false;
  if ((params.K % 64u) != 0u || (params.K % params.group_size) != 0u) return false;
  const std::uint64_t align = (params.bits == 4u || params.bits == 8u) ? 8u : 4u;
  if ((w.offset % align) != 0u) return false;

  std::uint32_t tier = 0u;
  std::uint32_t tm = 16u, tn = 16u, thr = 64u;
  if (params.M >= 96u && (params.N > 1024u || x_f16)) {
    tier = 3u; tm = 128u; tn = 64u; thr = 256u;
  } else if (params.M >= 33u && !x_f16) {
    tier = 2u; tm = 64u; tn = 32u; thr = 128u;
  } else if (params.M >= 17u && !x_f16) {
    tier = 1u; tm = 32u; tn = 32u; thr = 128u;
  } else if (params.M >= 3u && params.M <= 16u) {
    tier = 0u; tm = 16u; tn = 16u; thr = 64u;
  } else {
    return false;
  }

  id<MTLComputePipelineState> pso = get_nax_fast_pso(params.bits, x_f16, tier);
  if (!pso) return false;
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
  stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
  stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, (params.N + tn - 1u) / tn, 1),
                  MTLSizeMake(thr, 1, 1));
  return true;
}

bool try_encode_qgemm_swiglu_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y, const QgemmParams& params) {
  if (nax_fast_disabled() || !stream.using_metal4() || !OxilContext::instance().caps().has_metal4_nax) {
    return false;
  }
  if ((params.flags & 1u) != 0u || fast_bits_idx(params.bits) < 0) return false;
  // Fuse SwiGLU for M=3..16 (`occ16`, 4 KB SRAM) and M=17..64 (`m64_n32`, 8 KB SRAM, 1x weight
  // read at M=64). M>=65 prefill uses separate 51+ TFLOP/s `m128_n64` to avoid register spill.
  if (params.M < 3u || params.M > 64u || (params.K % 64u) != 0u || (params.K % params.group_size) != 0u) {
    return false;
  }
  const std::uint64_t align = (params.bits == 4u || params.bits == 8u) ? 8u : 4u;
  if ((wg.offset % align) != 0u || (wu.offset % align) != 0u) return false;

  const bool is_m64 = (params.M >= 17u);
  const std::uint32_t tm = is_m64 ? 64u : 16u;
  const std::uint32_t tn = is_m64 ? 32u : 16u;
  const std::uint32_t thr = is_m64 ? 128u : 64u;
  id<MTLComputePipelineState> pso = get_nax_swiglu_fast_pso(params.bits, is_m64);
  if (!pso) return false;
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0);
  stream.set_buffer(wg, 1); stream.set_buffer(sg, 2); stream.set_buffer(bg, 3);
  stream.set_buffer(wu, 4); stream.set_buffer(su, 5); stream.set_buffer(bu, 6);
  stream.set_buffer(y, 7); stream.set_bytes(&params, sizeof(params), 8);
  stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, (params.N + tn - 1u) / tn, 1),
                  MTLSizeMake(thr, 1, 1));
  return true;
}

bool try_encode_qgemm_multi4_nax_fast(
    OxilCommandStream& stream, const BufRef& x, const QgemmMulti4Target targets[4],
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t dtype_flags) {
  if (nax_fast_disabled() || !stream.using_metal4() || !OxilContext::instance().caps().has_metal4_nax) {
    return false;
  }
  if (bits != 4u || (dtype_flags & 1u) != 0u || m < 5u || m > 16u || (k % 64u) != 0u || (k % gs) != 0u) {
    return false;
  }
  int first_active = -1;
  Multi4Occ16Params mp{m, k, gs, dtype_flags, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  std::uint32_t running = 0u;
  for (int i = 0; i < 4; ++i) {
    mp.N[i] = targets[i].n;
    if (targets[i].n > 0u) {
      if ((targets[i].w.offset % 8u) != 0u) return false;
      if (first_active < 0) first_active = i;
      running += (targets[i].n + 15u) / 16u;
    }
    mp.tile_end[i] = running;
  }
  if (first_active < 0 || running == 0u) return false;
  id<MTLComputePipelineState> pso = get_nax_multi4_occ16_pso();
  if (!pso) return false;
  auto pick = [&](int i) -> const QgemmMulti4Target& {
    return (targets[i].n > 0u) ? targets[i] : targets[first_active];
  };
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0);
  for (int i = 0; i < 4; ++i) {
    const auto& t = pick(i);
    stream.set_buffer(t.w, static_cast<std::uint32_t>(1 + i * 3));
    stream.set_buffer(t.s, static_cast<std::uint32_t>(2 + i * 3));
    stream.set_buffer(t.b, static_cast<std::uint32_t>(3 + i * 3));
    stream.set_buffer(t.y, static_cast<std::uint32_t>(13 + i));
  }
  stream.set_bytes(&mp, sizeof(mp), 17);
  stream.dispatch(MTLSizeMake(1, running, 1), MTLSizeMake(64, 1, 1));
  return true;
}

std::uint32_t try_encode_lm_head_argmax_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params) {
  if (nax_fast_disabled() || !stream.using_metal4() || !OxilContext::instance().caps().has_metal4_nax) {
    return 0u;
  }
  if ((params.flags & 1u) != 0u || fast_bits_idx(params.bits) < 0 || params.M < 3u) return 0u;
  if ((params.K % 64u) != 0u || (params.K % params.group_size) != 0u) return 0u;
  const std::uint64_t align = (params.bits == 4u || params.bits == 8u) ? 8u : 4u;
  if ((w.offset % align) != 0u) return 0u;

  const bool is_m64 = (params.M >= 33u);
  const std::uint32_t tm = is_m64 ? 64u : 16u;
  const std::uint32_t n_tiles = (params.N + 31u) / 32u;
  id<MTLComputePipelineState> pso = get_nax_argmax_fast_pso(params.bits, is_m64);
  if (!pso) return 0u;
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2); stream.set_buffer(b, 3);
  stream.set_buffer(tile_vals, 4); stream.set_buffer(tile_ids, 5);
  stream.set_bytes(&params, sizeof(params), 6);
  stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, n_tiles, 1), MTLSizeMake(128, 1, 1));
  return n_tiles;
}

void warmup_qgemm_nax_fast_psos(std::uint32_t bits) {
  if (nax_fast_disabled() || !OxilContext::instance().caps().has_metal4_nax) return;
  if (fast_bits_idx(bits) < 0) return;
  for (std::uint32_t tier = 0u; tier < 4u; ++tier) (void)get_nax_fast_pso(bits, false, tier);
  (void)get_nax_swiglu_fast_pso(bits, false);
  (void)get_nax_swiglu_fast_pso(bits, true);
  (void)get_nax_argmax_fast_pso(bits, false);
  (void)get_nax_argmax_fast_pso(bits, true);
  if (bits == 4u) (void)get_nax_multi4_occ16_pso();
}

}  // namespace oxil::metal
