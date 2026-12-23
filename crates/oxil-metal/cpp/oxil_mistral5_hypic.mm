#import "oxil_mistral5_runtime.hpp"
#import "oxil_mistral5_state.hpp"
#import "shaders/mistral5_gdp_hypic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

struct M5HypicAffineParamsHost {
  std::uint32_t T, start_t, n_heads, num_householder, n_layers, pad0, pad1, pad2;
};

struct M5GdpTestParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5HypicPsoTable {
  bool initialized = false;
  id<MTLComputePipelineState> affine_init = nil;
  id<MTLComputePipelineState> affine_step = nil;
  id<MTLComputePipelineState> affine_quant_f16 = nil;
  id<MTLComputePipelineState> compose_affine = nil;
};

M5HypicPsoTable& mistral5_hypic_psos() {
  static M5HypicPsoTable tbl;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (tbl.initialized) return tbl;
  auto& ctx = OxilContext::instance();
  const std::string src = build_mistral5_gdp_hypic_source();
  auto get = [&](const char* key, const char* fn) {
    return ctx.get_pipeline(key, src.c_str(), fn, 31u);
  };
  tbl.affine_init = get("m5_gdp_affine_init", "oxil_m5_gdp_affine_init");
  tbl.affine_step = get("m5_gdp_affine_step_v2", "oxil_m5_gdp_affine_step");
  tbl.affine_quant_f16 = get("m5_gdp_affine_quant_f16", "oxil_m5_gdp_affine_quant_f16");
  tbl.compose_affine = get("m5_gdp_compose_affine", "oxil_m5_gdp_compose_affine");
  ctx.flush_binary_archive();
  tbl.initialized = true;
  return tbl;
}

inline std::uint32_t m5_hypic_probe_count(std::uint32_t n_layers) {
  if (n_layers == 0u) return 0u;
  if (n_layers == 32u) return 4u;
  const std::uint32_t last = n_layers - 1u;
  std::uint32_t cand[4] = {0u, last / 3u, (last * 2u) / 3u, last};
  std::uint32_t cnt = 0u;
  for (std::uint32_t i = 0u; i < 4u; ++i) {
    if (cnt == 0u || cand[i] != cand[cnt - 1u]) cand[cnt++] = cand[i];
  }
  return cnt;
}

void ensure_hypic_buffers_locked(Mistral5EngineImpl& eng) {
  if (eng.hypic_a_buf && eng.hypic_b_buf && eng.hypic_a_f16_buf && eng.hypic_b_f16_buf &&
      eng.hypic_a_scales_buf && eng.hypic_b_scales_buf && eng.hypic_seam_probe_buf) {
    return;
  }
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t L = std::max<std::size_t>(eng.num_gdp_layers, 1u);
  const std::size_t H = eng.gdp_heads;
  const std::size_t a_elems = L * H * 128u * 128u;
  const std::size_t b_elems = L * H * 64u * 128u;
  const std::size_t s_elems = L * H;
  const std::size_t p_layers = std::max<std::size_t>(m5_hypic_probe_count(eng.num_gdp_layers), 1u);

  eng.hypic_a_buf = [dev newBufferWithLength:a_elems * sizeof(float)
                                     options:MTLResourceStorageModeShared];
  eng.hypic_b_buf = [dev newBufferWithLength:b_elems * sizeof(float)
                                     options:MTLResourceStorageModeShared];
  eng.hypic_a_f16_buf = [dev newBufferWithLength:a_elems * 2u
                                         options:MTLResourceStorageModeShared];
  eng.hypic_b_f16_buf = [dev newBufferWithLength:b_elems * 2u
                                         options:MTLResourceStorageModeShared];
  eng.hypic_a_scales_buf = [dev newBufferWithLength:s_elems * sizeof(float)
                                            options:MTLResourceStorageModeShared];
  eng.hypic_b_scales_buf = [dev newBufferWithLength:s_elems * sizeof(float)
                                            options:MTLResourceStorageModeShared];
  eng.hypic_seam_probe_buf = [dev newBufferWithLength:p_layers * H * 64u * 128u * 2u
                                              options:MTLResourceStorageModeShared];
  if (!eng.hypic_a_buf || !eng.hypic_b_buf || !eng.hypic_a_f16_buf || !eng.hypic_b_f16_buf ||
      !eng.hypic_a_scales_buf || !eng.hypic_b_scales_buf || !eng.hypic_seam_probe_buf) {
    throw std::runtime_error("oxil-metal m5: HYPIC GDP affine buffer allocation failed");
  }
#if OXIL_HAS_METAL32_SDK
  eng.engine_res_dirty = true;
#endif
}

inline std::uint16_t f32_to_bf16_round(float f) {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline void append_u32_le(rust::Vec<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
}

inline void append_bytes(rust::Vec<std::uint8_t>& out, const void* ptr, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(ptr);
  const std::size_t old_sz = out.size();
  out.reserve(old_sz + n);
  for (std::size_t i = 0u; i < n; ++i) out.push_back(p[i]);
}

inline std::uint32_t read_u32_le(const std::uint8_t* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8u) |
         (std::uint32_t(p[2]) << 16u) | (std::uint32_t(p[3]) << 24u);
}

}  // namespace

void m5_encode_hypic_affine_step(
    OxilCommandStream& s,
    const Mistral5EngineImpl& e,
    std::uint32_t gdp_idx,
    const BufRef& k_ref,
    const BufRef& v_ref,
    const BufRef& g_ref,
    const BufRef& b_ref,
    std::uint32_t T,
    std::uint32_t start_t) {
  if (!e.hypic_a_buf || !e.hypic_b_buf || start_t >= T) return;
  const auto& hpsos = mistral5_hypic_psos();
  const std::size_t a_off = std::size_t(gdp_idx) * e.gdp_heads * 128u * 128u * sizeof(float);
  const std::size_t b_off = std::size_t(gdp_idx) * e.gdp_heads * 64u * 128u * sizeof(float);
  const M5HypicAffineParamsHost hp{T, start_t, e.gdp_heads, e.gdp_hh, e.num_gdp_layers, 0u, 0u, 0u};
  s.set_pipeline(hpsos.affine_step);
  s.set_buffer(k_ref, 0u);
  s.set_buffer(v_ref, 1u);
  s.set_buffer(g_ref, 2u);
  s.set_buffer(b_ref, 3u);
  s.set_buffer(mk_buf(e.hypic_a_buf, a_off), 4u);
  s.set_buffer(mk_buf(e.hypic_b_buf, b_off), 5u);
  s.set_bytes(&hp, sizeof(hp), 6u);
  s.dispatch(MTLSizeMake(12u, e.gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));
}

void oxil_metal_m5_hypic_begin_chunk(std::uint64_t handle, std::uint32_t seam_skip_tokens) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    ensure_hypic_buffers_locked(*eng);
    const auto& hpsos = mistral5_hypic_psos();
    auto& s = *eng->stream;
    s.begin();
    eng->sync_residency_and_attach_stage_slots(s, eng->stages.size() + 1u, nullptr, 0u);
    const M5HypicAffineParamsHost hp{
        0u, 0u, eng->gdp_heads, eng->gdp_hh, eng->num_gdp_layers, 0u, 0u, 0u};
    s.set_pipeline(hpsos.affine_init);
    s.set_buffer(mk_buf(eng->hypic_a_buf), 0u);
    s.set_buffer(mk_buf(eng->hypic_b_buf), 1u);
    s.set_bytes(&hp, sizeof(hp), 2u);
    s.dispatch(MTLSizeMake(12u, eng->gdp_heads, eng->num_gdp_layers), MTLSizeMake(128u, 1u, 1u));
    s.commit_and_wait();
    eng->hypic_recording = true;
    eng->hypic_seam_probe_captured = false;
    eng->hypic_slot_id = eng->active_slot_id;
    eng->hypic_seam_skip = seam_skip_tokens;
    eng->hypic_skip_remaining = seam_skip_tokens;
  }
}

void oxil_metal_m5_hypic_abort_chunk(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  eng->hypic_recording = false;
  eng->hypic_seam_probe_captured = false;
  eng->hypic_skip_remaining = 0u;
}

void oxil_metal_m5_snapshot_gdp_probes(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint32_t> layer_indices,
    rust::Slice<std::uint16_t> out_bf16) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  const auto& sl = eng->require_slot(slot_id);
  const std::size_t per_layer = std::size_t(eng->gdp_heads) * 64u * 128u;
  if (out_bf16.size() != layer_indices.size() * per_layer) {
    throw std::runtime_error("oxil-metal m5: snapshot_gdp_probes output length mismatch");
  }
  for (std::size_t i = 0u; i < layer_indices.size(); ++i) {
    const std::uint32_t li = layer_indices[i];
    if (li >= sl.gdp_states.size()) {
      throw std::runtime_error("oxil-metal m5: snapshot_gdp_probes layer index out of range");
    }
    const auto* src = static_cast<const float*>(sl.gdp_states[li].ssm_state.contents);
    std::uint16_t* dst = out_bf16.data() + i * per_layer;
    for (std::size_t k = 0u; k < per_layer; ++k) {
      dst[k] = f32_to_bf16_round(src[k]);
    }
  }
}

// Compact M5H1 binary blob layout:
//   [0..4]   magic "M5H1"
//   [4..8]   seam_skip_tokens (u32)
//   [8..12]  num_gdp_layers (u32)
//   [12..16] n_heads (u32)
//   [16..20] probe_bytes_len (u32)
//   [20..24] conv_total_bytes (u32)
//   [24..28] hidden_bytes (u32)
//   [28..32] nonzero_a_heads (u32)
//   a_scales[L*H] f32 | b_scales[L*H] f32 | A_f16[nonzero_a_heads * 128*128 * 2B] |
//   B_f16[L*H * 64*128 * 2B] | end_conv[conv_total_bytes] | end_saved_hidden[hidden_bytes] |
//   seam_probe_bf16[probe_bytes_len]
rust::Vec<std::uint8_t> oxil_metal_m5_hypic_finish_chunk(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> seam_probe_bytes) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    const bool use_inline_probe = seam_probe_bytes.empty() && eng->hypic_seam_probe_captured && eng->hypic_seam_probe_buf;
    const std::size_t probe_len = use_inline_probe
        ? (std::size_t(m5_hypic_probe_count(eng->num_gdp_layers)) * eng->gdp_heads * 64u * 128u * 2u)
        : seam_probe_bytes.size();
    eng->hypic_recording = false;
    eng->hypic_seam_probe_captured = false;
    eng->hypic_skip_remaining = 0u;
    if (probe_len == 0u) return {};
    ensure_hypic_buffers_locked(*eng);
    const auto& sl = eng->require_slot(slot_id);
    const auto& hpsos = mistral5_hypic_psos();

    auto& s = *eng->stream;
    s.begin();
    eng->sync_residency_and_attach_stage_slots(s, eng->stages.size() + 1u, nullptr, 0u);
    const M5HypicAffineParamsHost hp{
        0u, 0u, eng->gdp_heads, eng->gdp_hh, eng->num_gdp_layers, 0u, 0u, 0u};
    s.set_pipeline(hpsos.affine_quant_f16);
    s.set_buffer(mk_buf(eng->hypic_a_buf), 0u);
    s.set_buffer(mk_buf(eng->hypic_b_buf), 1u);
    s.set_buffer(mk_buf(eng->hypic_a_f16_buf), 2u);
    s.set_buffer(mk_buf(eng->hypic_b_f16_buf), 3u);
    s.set_buffer(mk_buf(eng->hypic_a_scales_buf), 4u);
    s.set_buffer(mk_buf(eng->hypic_b_scales_buf), 5u);
    s.set_bytes(&hp, sizeof(hp), 6u);
    s.dispatch(MTLSizeMake(eng->gdp_heads, eng->num_gdp_layers, 1u), MTLSizeMake(256u, 1u, 1u));
    s.commit_and_wait();

    const std::size_t lh_cnt = std::size_t(eng->num_gdp_layers) * eng->gdp_heads;
    const auto* a_sc = static_cast<const float*>(eng->hypic_a_scales_buf.contents);
    const auto* b_sc = static_cast<const float*>(eng->hypic_b_scales_buf.contents);
    std::uint32_t nonzero_a = 0u;
    for (std::size_t i = 0u; i < lh_cnt; ++i) {
      if (a_sc[i] > 0.0f) ++nonzero_a;
    }

    std::size_t conv_total = 0u;
    for (const auto& g : sl.gdp_states) conv_total += g.conv_state.length;
    const std::size_t hidden_bytes = std::size_t(eng->dim) * 2u;
    const std::size_t a_head_bytes = 128u * 128u * 2u;
    const std::size_t b_total_bytes = lh_cnt * 64u * 128u * 2u;

    rust::Vec<std::uint8_t> out;
    out.reserve(
        32u + lh_cnt * 8u + std::size_t(nonzero_a) * a_head_bytes + b_total_bytes +
        conv_total + hidden_bytes + probe_len);
    const char magic[4] = {'M', '5', 'H', '1'};
    append_bytes(out, magic, 4u);
    append_u32_le(out, eng->hypic_seam_skip);
    append_u32_le(out, eng->num_gdp_layers);
    append_u32_le(out, eng->gdp_heads);
    append_u32_le(out, static_cast<std::uint32_t>(probe_len));
    append_u32_le(out, static_cast<std::uint32_t>(conv_total));
    append_u32_le(out, static_cast<std::uint32_t>(hidden_bytes));
    append_u32_le(out, nonzero_a);
    append_bytes(out, a_sc, lh_cnt * sizeof(float));
    append_bytes(out, b_sc, lh_cnt * sizeof(float));

    const auto* a_f16 = static_cast<const std::uint8_t*>(eng->hypic_a_f16_buf.contents);
    for (std::size_t i = 0u; i < lh_cnt; ++i) {
      if (a_sc[i] > 0.0f) {
        append_bytes(out, a_f16 + i * a_head_bytes, a_head_bytes);
      }
    }
    append_bytes(out, eng->hypic_b_f16_buf.contents, b_total_bytes);
    for (const auto& g : sl.gdp_states) {
      append_bytes(out, g.conv_state.contents, g.conv_state.length);
    }
    append_bytes(out, sl.saved_hidden_buf.contents, hidden_bytes);
    if (use_inline_probe) {
      append_bytes(out, eng->hypic_seam_probe_buf.contents, probe_len);
    } else if (!seam_probe_bytes.empty()) {
      append_bytes(out, seam_probe_bytes.data(), seam_probe_bytes.size());
    }
    return out;
  }
}

void oxil_metal_m5_hypic_compose_chunk(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> blob,
    std::uint32_t new_kv_pos,
    std::uint32_t new_mtp_kv_pos) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (blob.size() < 32u || std::memcmp(blob.data(), "M5H1", 4u) != 0) {
      throw std::runtime_error("oxil-metal m5: invalid M5H1 HYPIC blob magic");
    }
    const std::uint32_t n_layers = read_u32_le(blob.data() + 8u);
    const std::uint32_t n_heads = read_u32_le(blob.data() + 12u);
    const std::uint32_t probe_len = read_u32_le(blob.data() + 16u);
    const std::uint32_t conv_total = read_u32_le(blob.data() + 20u);
    const std::uint32_t hidden_bytes = read_u32_le(blob.data() + 24u);
    const std::uint32_t nonzero_a = read_u32_le(blob.data() + 28u);
    if (n_layers != eng->num_gdp_layers || n_heads != eng->gdp_heads ||
        hidden_bytes != std::size_t(eng->dim) * 2u) {
      throw std::runtime_error("oxil-metal m5: M5H1 HYPIC blob dimension mismatch");
    }

    const std::size_t lh_cnt = std::size_t(n_layers) * n_heads;
    const std::size_t a_head_bytes = 128u * 128u * 2u;
    const std::size_t b_total_bytes = lh_cnt * 64u * 128u * 2u;
    const std::size_t expected_sz =
        32u + lh_cnt * 8u + std::size_t(nonzero_a) * a_head_bytes + b_total_bytes +
        conv_total + hidden_bytes + probe_len;
    if (blob.size() != expected_sz) {
      throw std::runtime_error("oxil-metal m5: M5H1 HYPIC blob truncated or malformed");
    }

    ensure_hypic_buffers_locked(*eng);
    auto& sl = eng->require_slot(slot_id);
    if ((!sl.dsa_caches.empty() && new_kv_pos > sl.dsa_caches[0].cap) ||
        new_mtp_kv_pos > new_kv_pos ||
        (eng->mtp.enabled && new_mtp_kv_pos > sl.mtp_dsa_cache.cap)) {
      throw std::runtime_error("oxil-metal m5: M5H1 new_kv_pos / new_mtp_kv_pos out of slot capacity");
    }
    std::size_t conv_check = 0u;
    for (const auto& g : sl.gdp_states) conv_check += g.conv_state.length;
    if (conv_check != conv_total) {
      throw std::runtime_error("oxil-metal m5: M5H1 conv_total mismatch");
    }
    const std::uint8_t* p = blob.data() + 32u;

    std::memcpy(eng->hypic_a_scales_buf.contents, p, lh_cnt * sizeof(float));
    const auto* a_sc = static_cast<const float*>(eng->hypic_a_scales_buf.contents);
    p += lh_cnt * sizeof(float);
    std::memcpy(eng->hypic_b_scales_buf.contents, p, lh_cnt * sizeof(float));
    p += lh_cnt * sizeof(float);

    auto* a_dst = static_cast<std::uint8_t*>(eng->hypic_a_f16_buf.contents);
    std::uint32_t unpacked = 0u;
    for (std::size_t i = 0u; i < lh_cnt; ++i) {
      if (a_sc[i] > 0.0f) {
        if (unpacked >= nonzero_a) {
          throw std::runtime_error("oxil-metal m5: M5H1 nonzero_a count mismatch");
        }
        std::memcpy(a_dst + i * a_head_bytes, p, a_head_bytes);
        p += a_head_bytes;
        ++unpacked;
      }
    }
    if (unpacked != nonzero_a) {
      throw std::runtime_error("oxil-metal m5: M5H1 nonzero_a underflow mismatch");
    }
    std::memcpy(eng->hypic_b_f16_buf.contents, p, b_total_bytes);
    p += b_total_bytes;
    const std::uint8_t* conv_src = p;

    // Single Metal 4 CB: compose all 32 GDP layers in-place (`S_out = S_in @ A + B`, ~0.2 ms!).
    const auto& hpsos = mistral5_hypic_psos();
    auto& s = *eng->stream;
    s.begin();
    eng->sync_residency_and_attach_stage_slots(s, eng->stages.size() + 1u, &slot_id, 1u);
    const M5HypicAffineParamsHost hp{
        0u, 0u, eng->gdp_heads, eng->gdp_hh, eng->num_gdp_layers, 0u, 0u, 0u};
    s.set_pipeline(hpsos.compose_affine);
    for (std::uint32_t l = 0u; l < eng->num_gdp_layers; ++l) {
      const std::size_t a_off = std::size_t(l) * eng->gdp_heads * a_head_bytes;
      const std::size_t b_off = std::size_t(l) * eng->gdp_heads * 64u * 128u * 2u;
      const std::size_t s_off = std::size_t(l) * eng->gdp_heads * sizeof(float);
      s.set_buffer(mk_buf(sl.gdp_states[l].ssm_state), 0u);
      s.set_buffer(mk_buf(eng->hypic_a_f16_buf, a_off), 1u);
      s.set_buffer(mk_buf(eng->hypic_b_f16_buf, b_off), 2u);
      s.set_buffer(mk_buf(eng->hypic_a_scales_buf, s_off), 3u);
      s.set_buffer(mk_buf(eng->hypic_b_scales_buf, s_off), 4u);
      s.set_bytes(&hp, sizeof(hp), 5u);
      s.dispatch(MTLSizeMake(4u, eng->gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    s.commit_and_wait();

    // Commit host-side conv states, saved hidden, and cursor ONLY after GPU composition succeeds.
    for (auto& g : sl.gdp_states) {
      std::memcpy(g.conv_state.contents, conv_src, g.conv_state.length);
      conv_src += g.conv_state.length;
    }
    std::memcpy(sl.saved_hidden_buf.contents, conv_src, hidden_bytes);
    sl.kv_pos = new_kv_pos;
    sl.mtp_kv_pos = new_mtp_kv_pos;
    sl.last_spec_len = 0u;
    sl.mtp_step0_synced = false;
  }
}

float oxil_metal_m5_verify_hypic_gdp() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const auto& psos = mistral5_psos();
    const auto& hpsos = mistral5_hypic_psos();

    constexpr std::uint32_t T = 128u;
    constexpr std::uint32_t H = 4u;
    constexpr std::uint32_t HH = 3u;
    const std::size_t s_bytes = H * 64u * 128u * sizeof(float);

    id<MTLBuffer> q_buf = [dev newBufferWithLength:T * H * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_buf = [dev newBufferWithLength:T * H * HH * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_buf = [dev newBufferWithLength:T * H * HH * 64u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> g_buf = [dev newBufferWithLength:T * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [dev newBufferWithLength:T * H * HH * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_exact = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_hypic = [dev newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> probe32 = [dev newBufferWithLength:H * 64u * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_bf16 = [dev newBufferWithLength:T * H * 64u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> a_f32 = [dev newBufferWithLength:H * 128u * 128u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_f32 = [dev newBufferWithLength:H * 64u * 128u * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> a_f16 = [dev newBufferWithLength:H * 128u * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_f16 = [dev newBufferWithLength:H * 64u * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> a_sc = [dev newBufferWithLength:H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sc = [dev newBufferWithLength:H * sizeof(float) options:MTLResourceStorageModeShared];

    std::uint64_t rng = 0xCAFEBABE12345678ULL;
    auto next_f = [&]() -> float {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40u) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    };

    auto* se = static_cast<float*>(s_exact.contents);
    auto* sh = static_cast<float*>(s_hypic.contents);
    for (std::size_t i = 0u; i < H * 64u * 128u; ++i) {
      const float val = next_f() * 0.5f;
      se[i] = val;
      sh[i] = val;
    }
    auto* qp = static_cast<std::uint16_t*>(q_buf.contents);
    for (std::size_t i = 0u; i < T * H * 128u; ++i) qp[i] = f32_to_bf16_round(next_f() * 0.08f);

    // L2-normalized keys (matching real GDP) + diverse decays across heads (fast & slow!).
    auto* kp = static_cast<std::uint16_t*>(k_buf.contents);
    for (std::size_t blk = 0u; blk < T * H * HH; ++blk) {
      float tmp[128];
      float ss = 1e-6f;
      for (int c = 0; c < 128; ++c) { tmp[c] = next_f(); ss += tmp[c] * tmp[c]; }
      const float inv = 1.0f / std::sqrt(ss);
      for (int c = 0; c < 128; ++c) kp[blk * 128u + c] = f32_to_bf16_round(tmp[c] * inv);
    }
    auto* vp = static_cast<std::uint16_t*>(v_buf.contents);
    for (std::size_t i = 0u; i < T * H * HH * 64u; ++i) vp[i] = f32_to_bf16_round(next_f() * 0.5f);
    auto* gp = static_cast<float*>(g_buf.contents);
    for (std::uint32_t t = 0u; t < T; ++t) {
      gp[t * H + 0u] = 0.995f;
      gp[t * H + 1u] = 0.960f;
      gp[t * H + 2u] = 0.850f;
      gp[t * H + 3u] = 0.500f;  // fast-decaying head (tests a_scale -> 0 branch!)
    }
    auto* bp = static_cast<float*>(b_buf.contents);
    for (std::size_t i = 0u; i < T * H * HH; ++i) bp[i] = 0.1f + 0.7f * (0.5f * (next_f() + 1.0f));

    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 32;
        NSError* err = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&err];
        if (rset) {
          for (id<MTLBuffer> buf : {q_buf, k_buf, v_buf, g_buf, b_buf, s_exact, s_hypic, probe32,
                                    out_bf16, a_f32, b_f32, a_f16, b_f16, a_sc, b_sc}) {
            [rset addAllocation:buf];
          }
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif

    // 1. Exact sequential GDP H=3 over all T=128 tokens into s_exact + inline BF16 seam probe at t=32.
    const M5GdpTestParamsHost gtp{T, H, 128u, 64u, HH, 1u, 0u, 0.0f, 1e-5f, 0u, 32u, 0u};
    stream.set_pipeline(psos.gdp_recur_h3);
    stream.set_buffer(mk_buf(q_buf), 0u);
    stream.set_buffer(mk_buf(k_buf), 1u);
    stream.set_buffer(mk_buf(v_buf), 2u);
    stream.set_buffer(mk_buf(g_buf), 3u);
    stream.set_buffer(mk_buf(b_buf), 4u);
    stream.set_buffer(mk_buf(s_exact), 5u);
    stream.set_buffer(mk_buf(out_bf16), 6u);
    stream.set_buffer(mk_buf(probe32), 7u);
    stream.set_bytes(&gtp, sizeof(gtp), 8u);
    stream.dispatch(MTLSizeMake(4u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    // 2. HYPIC path: run first 32 tokens sequentially on s_hypic, record affine on [32..128), quantize, compose!
    const M5GdpTestParamsHost gtp32{32u, H, 128u, 64u, HH, 1u, 0u, 0.0f, 1e-5f, 0u, 0u, 0u};
    stream.set_pipeline(psos.gdp_recur_h3);
    stream.set_buffer(mk_buf(q_buf), 0u);
    stream.set_buffer(mk_buf(k_buf), 1u);
    stream.set_buffer(mk_buf(v_buf), 2u);
    stream.set_buffer(mk_buf(g_buf), 3u);
    stream.set_buffer(mk_buf(b_buf), 4u);
    stream.set_buffer(mk_buf(s_hypic), 5u);
    stream.set_buffer(mk_buf(out_bf16), 6u);
    stream.set_buffer(mk_buf(s_hypic), 7u);
    stream.set_bytes(&gtp32, sizeof(gtp32), 8u);
    stream.dispatch(MTLSizeMake(4u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();

    // Verify inline probe32 BF16 snapshot matches s_hypic at t=32 bit-for-bit!
    const auto* p32 = static_cast<const std::uint16_t*>(probe32.contents);
    for (std::size_t i = 0u; i < H * 64u * 128u; ++i) {
      const std::uint16_t exp_bf = f32_to_bf16_round(sh[i]);
      if (p32[i] != exp_bf) {
        throw std::runtime_error("oxil-metal m5 inline probe_at_t mismatch at idx=" + std::to_string(i));
      }
    }

    stream.begin();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) stream.use_residency_set(rset);
    }
#endif
    const M5HypicAffineParamsHost hp_init{T, 32u, H, HH, 1u, 0u, 0u, 0u};
    stream.set_pipeline(hpsos.affine_init);
    stream.set_buffer(mk_buf(a_f32), 0u);
    stream.set_buffer(mk_buf(b_f32), 1u);
    stream.set_bytes(&hp_init, sizeof(hp_init), 2u);
    stream.dispatch(MTLSizeMake(12u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(hpsos.affine_step);
    stream.set_buffer(mk_buf(k_buf), 0u);
    stream.set_buffer(mk_buf(v_buf), 1u);
    stream.set_buffer(mk_buf(g_buf), 2u);
    stream.set_buffer(mk_buf(b_buf), 3u);
    stream.set_buffer(mk_buf(a_f32), 4u);
    stream.set_buffer(mk_buf(b_f32), 5u);
    stream.set_bytes(&hp_init, sizeof(hp_init), 6u);
    stream.dispatch(MTLSizeMake(12u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(hpsos.affine_quant_f16);
    stream.set_buffer(mk_buf(a_f32), 0u);
    stream.set_buffer(mk_buf(b_f32), 1u);
    stream.set_buffer(mk_buf(a_f16), 2u);
    stream.set_buffer(mk_buf(b_f16), 3u);
    stream.set_buffer(mk_buf(a_sc), 4u);
    stream.set_buffer(mk_buf(b_sc), 5u);
    stream.set_bytes(&hp_init, sizeof(hp_init), 6u);
    stream.dispatch(MTLSizeMake(H, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(hpsos.compose_affine);
    stream.set_buffer(mk_buf(s_hypic), 0u);
    stream.set_buffer(mk_buf(a_f16), 1u);
    stream.set_buffer(mk_buf(b_f16), 2u);
    stream.set_buffer(mk_buf(a_sc), 3u);
    stream.set_buffer(mk_buf(b_sc), 4u);
    stream.set_bytes(&hp_init, sizeof(hp_init), 5u);
    stream.dispatch(MTLSizeMake(4u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();

#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; }
    }
#endif

    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0u; i < H * 64u * 128u; ++i) {
      const double d = double(sh[i]) - double(se[i]);
      err2 += d * d;
      ref2 += double(se[i]) * double(se[i]);
    }
    return static_cast<float>(std::sqrt(err2 / std::max(ref2, 1e-12)));
  }
}

}  // namespace oxil::metal
