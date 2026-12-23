#include "oxil_univ_fusion.hpp"
#include "shaders/qgemm_m3.hpp"
#include "shaders/qgemm_m4_nax.hpp"
#include "shaders/univ_fusion.hpp"

#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace oxil::metal {
namespace {
bool enabled(const char* key) {
  const char* val = std::getenv(key);
  return val && std::strcmp(val, "1") == 0;
}

id<MTLComputePipelineState> fusion_pso(bool nax, bool glu, unsigned tm, unsigned gs) {
  // OxilContext owns these pipelines for the process lifetime.
  static thread_local __unsafe_unretained id<MTLComputePipelineState> cache[2][2][2][3] = {};
  auto& cached = cache[nax][glu][tm == 16][gs == 32 ? 0 : (gs == 64 ? 1 : 2)];
  if (cached) return cached;
  auto& ctx = OxilContext::instance();
  const bool bf = ctx.caps().has_metal32_bfloat;
  const std::string key = std::string("univ_q4_") + (nax ? "nax" : "mma") +
      (glu ? "_glu" : "_group") + std::to_string(tm) + "_" + std::to_string(gs);
  if (auto pso = ctx.find_pipeline(key)) {
    cached = pso;
    return pso;
  }
  std::string src = nax ? kQgemmM4NaxSource : build_qgemm_m3_source(bf, 4, int(gs));
  src += "\n#define OXIL_FUSION_NAX " + std::to_string(nax) +
         "\n#define OXIL_FUSION_GLU " + std::to_string(glu) +
         "\n#define OXIL_FUSION_TM " + std::to_string(tm) + "\n";
  src += kUnivFusion;
  auto pso = ctx.get_pipeline(key, src.c_str(), "univ_fused_q4", nax ? 40u : (bf ? 32u : 31u));
  cached = pso;
  return pso;
}

bool try_fuse(UnivEngineImpl& eng, const BufRef& input, unsigned m, const BufRef* px,
              const BufRef* pu, std::initializer_list<UnivProjection> ops, bool glu) {
  static const bool groups = enabled("OXIL_UNIV_Q4_GROUP");
  static const bool swiglu = enabled("OXIL_UNIV_Q4_SWIGLU");
  if (!(glu ? swiglu : groups) || eng.reference_forward || ops.size() < 2 || ops.size() > 4 || m < 2 || m > 16 ||
      eng.layers.empty() || !eng.layers.front().attn_gate_proj.present) return false;
  const auto& caps = OxilContext::instance().caps();
  auto& stream = *eng.stream;
  const bool nax = stream.using_metal4() && caps.has_metal4_nax;
  // Preserve the skinny FP32 path on Apple7/8.
  if (!nax && (m < 3 || (!caps.has_metal32_bfloat && (m <= 4 || m > 8)))) return false;
  if (!caps.has_metal32_bfloat && (!px || !pu)) return false;
  const auto& first = ops.begin()->linear;
  if ((first.gs != 32 && first.gs != 64 && first.gs != 128) || first.cols % first.gs ||
      first.cols % 64 || (px ? px->offset : input.offset) % 8) return false;
  QgemmParams params[4]{};
  unsigned i = 0, tiles = 0;
  for (const auto& op : ops) {
    const auto& l = op.linear;
    if (!l.present || l.bits != 4 || l.gs != first.gs || l.is_f16 != first.is_f16 ||
        l.w.offset % 8 || l.cols != first.cols || !l.rows || l.rows % 64 ||
        (glu && l.rows != first.rows)) return false;
    params[i++] = {m, l.rows, l.cols, l.gs, 4u, 0u, 0u, l.is_f16 ? 2u : 0u, 0u, 0u, 0u, 0u};
    tiles += l.rows / 64;
  }
  const unsigned tm = m > 8 ? 16 : 8;
  stream.set_pipeline(fusion_pso(nax, glu, tm, first.gs));
  stream.set_buffer(px ? *px : input, 0);
  stream.set_buffer(pu ? *pu : input, 1);
  stream.set_bytes(params, sizeof(params), 2);
  for (unsigned j = 0; j < 4; ++j) {
    const auto& op = ops.begin()[j < i ? j : 0];
    stream.set_buffer(op.linear.w, 3 + j * 4);
    stream.set_buffer(op.linear.s, 4 + j * 4);
    stream.set_buffer(op.linear.b, 5 + j * 4);
    stream.set_buffer(op.output, 6 + j * 4);
  }
  stream.dispatch(MTLSizeMake(1, tiles, 1), MTLSizeMake(128, 1, 1));
  return true;
}
}  // namespace

bool can_join_draft_kv(const UnivEngineImpl& eng, unsigned count, unsigned width) {
  static const bool join = enabled("OXIL_UNIV_DFLASH_JOIN_KV");
  if (!join || count == 0 || count > 16 || width < 2 || width > 16 ||
      eng.dflash.max_ctx < count || eng.dflash.hidden_size % 64 ||
      eng.layers.empty() || !eng.layers.front().attn_gate_proj.present) return false;
  const auto compatible = [&](const UnivGpuLinear& l) {
    return l.present && (l.bits == 4 || l.bits == 6 || l.bits == 8) &&
           (l.gs == 32 || l.gs == 64 || l.gs == 128) && l.cols % l.gs == 0 &&
           l.cols == eng.dflash.hidden_size && l.rows == eng.dflash.n_kv * 128 &&
           l.w.offset % 8 == 0;
  };
  return std::all_of(eng.dflash.layers.begin(), eng.dflash.layers.end(), [&](const auto& layer) {
    return compatible(layer.k_proj) && compatible(layer.v_proj);
  });
}

void encode_joined_kv(UnivEngineImpl& eng, UnivSessionSlot& slot, const UnivJoinedKv& joined,
                      unsigned layer, unsigned width, float rope_step) {
  const auto& df = eng.dflash;
  const auto& ly = df.layers[layer];
  auto& stream = *eng.stream;
  const auto rows = joined.count + width;
  const bool prescale = !OxilContext::instance().caps().has_metal32_bfloat;
  if (prescale) {
    encode_prescale_x(stream, joined.hidden, joined.prescaled, joined.scale, rows, df.hidden_size);
    stream.barrier();
  }
  // Use one M tile for all committed context and masked draft rows. On
  // Apple7/8 automatic dispatch would otherwise read each matrix per 8 rows.
  if (prescale && rows > 8 && rows <= 16) {
    for (const auto& op : {UnivProjection{ly.k_proj, joined.k}, UnivProjection{ly.v_proj, joined.v}}) {
      const auto& l = op.linear;
      const QgemmParams p{rows, l.rows, l.cols, l.gs, l.bits, 0, 0, l.is_f16 ? 2u : 0u, 0, 0, 0, 0};
      stream.set_pipeline(get_qgemm_pso("oxil_qgemm_q4_m32_2x4", l.bits, l.gs));
      stream.set_buffer(joined.prescaled, 0);
      stream.set_buffer(joined.scale, 1);
      stream.set_buffer(l.w, 2);
      stream.set_buffer(l.s, 3);
      stream.set_buffer(l.b, 4);
      stream.set_buffer(op.output, 5);
      stream.set_bytes(&p, sizeof(p), 6);
      stream.dispatch(MTLSizeMake(1, l.rows / 64, 1), MTLSizeMake(128, 1, 1));
    }
  } else {
    encode_univ_group(eng, joined.hidden, rows, prescale ? &joined.prescaled : nullptr,
                      prescale ? &joined.scale : nullptr, {{ly.k_proj, joined.k}, {ly.v_proj, joined.v}});
  }
  stream.barrier();
  // Only prefix rows enter the persistent ring. The suffix is consumed by
  // the existing block QK/RoPE and attention kernels via offset views.
  const struct {
    unsigned heads, rows, capacity, write;
    std::int32_t start;
    float step, eps;
    unsigned f16;
  } p{df.n_kv, joined.count, df.max_ctx, joined.write_head, joined.start,
      rope_step, df.rms_eps, ly.k_norm.is_f16 ? 1u : 0u};
  stream.set_pipeline(eng.psos.df_ctx_scatter);
  stream.set_buffer(joined.k, 0);
  stream.set_buffer(joined.v, 1);
  stream.set_buffer(ly.k_norm.buf, 2);
  stream.set_buffer(OxilArena::wrap(slot.df_ring_k[layer], 0, slot.df_ring_k[layer].length), 3);
  stream.set_buffer(OxilArena::wrap(slot.df_ring_v[layer], 0, slot.df_ring_v[layer].length), 4);
  stream.set_bytes(&p, sizeof(p), 5);
  stream.dispatch(MTLSizeMake(1, 2 * df.n_kv, joined.count), MTLSizeMake(32, 1, 1));
}

void encode_univ_group(UnivEngineImpl& eng, const BufRef& input, unsigned m,
    const BufRef* px, const BufRef* pu, std::initializer_list<UnivProjection> projections) {
  if (try_fuse(eng, input, m, px, pu, projections, false)) return;
  for (const auto& op : projections)
    if (op.linear.present)
      encode_univ_linear(*eng.stream, *eng.arena, input, op.linear, op.output, m, px, pu);
}

bool encode_univ_swiglu(UnivEngineImpl& eng, const BufRef& input, unsigned m,
    const BufRef* px, const BufRef* pu, const UnivGpuLinear& gate, const UnivGpuLinear& up,
    const BufRef& output) {
  if (!try_fuse(eng, input, m, px, pu, {{gate, output}, {up, output}}, true)) return false;
  eng.stream->barrier();
  if (px && pu) {
    encode_prescale_x(*eng.stream, output, *px, *pu, m, gate.rows, false);
    eng.stream->barrier();
  }
  return true;
}
}  // namespace oxil::metal
