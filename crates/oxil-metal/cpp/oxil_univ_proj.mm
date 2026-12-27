#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

bool pack_univ_tree(
    const std::int8_t* parents,
    std::uint32_t m,
    std::uint32_t depth_packed[2],
    std::uint32_t tree_mask_packed[8]) {
  depth_packed[0] = 0u;
  depth_packed[1] = 0u;
  for (std::uint32_t i = 0u; i < 8u; ++i) tree_mask_packed[i] = 0u;
  if (parents == nullptr || m == 0u) return false;
  if (m > 16u) throw std::invalid_argument("oxil-metal univ: tree verify requires 1 <= m <= 16");
  if (parents[0] != -1) throw std::invalid_argument("oxil-metal univ: tree parents[0] must be -1");
  bool is_linear = true;
  std::uint32_t depth[16] = {}, mask[16] = {};
  mask[0] = 1u;
  for (std::uint32_t i = 1u; i < m; ++i) {
    const std::int8_t p = parents[i];
    if (p < 0 || static_cast<std::uint32_t>(p) >= i) {
      throw std::invalid_argument("oxil-metal univ: tree parents must be topological (0 <= p < i)");
    }
    const std::uint32_t pu = static_cast<std::uint32_t>(p);
    if (pu + 1u != i) is_linear = false;
    depth[i] = depth[pu] + 1u;
    mask[i] = mask[pu] | (1u << i);
  }
  if (is_linear) return false;
  for (std::uint32_t i = 0u; i < m; ++i) {
    depth_packed[i >> 3u] |= (depth[i] & 0xFu) << ((i & 7u) * 4u);
    tree_mask_packed[i >> 1u] |= (mask[i] & 0xFFFFu) << ((i & 1u) * 16u);
  }
  return true;
}

void encode_univ_linear(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const UnivGpuLinear& lin,
    const BufRef& y, std::uint32_t m, const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    std::uint32_t out_n, std::uint32_t prefix_rows, std::uint32_t tail_start) {
  if (lin.is_ggml) {
    encode_univ_ggml_linear(stream, arena, x, lin, y, m, prescaled_x, prescaled_unscale);
    return;
  }
  const std::uint32_t n = (out_n > 0u) ? out_n : lin.rows;
  const std::uint32_t flags = lin.is_f16 ? 2u : 0u;
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(stream, arena, x, lin.w, y, m, n, lin.cols, prescaled_x, prescaled_unscale, flags);
  } else {
    static const bool vector_prefill = glimmer_enabled("OXIL_UNIV_PREFILL_VEC");
    encode_qgemm_impl(
        stream, arena, x, lin.w, lin.s, lin.b, y, m, n, lin.cols, lin.bits, lin.gs,
        prefix_rows, tail_start, 0u, prescaled_x, prescaled_unscale, flags, 0u, 0u, nullptr, 0u,
        vector_prefill && m >= 128u && !prefix_rows && prescaled_x && prescaled_unscale &&
        (lin.cols == 6656u || n == 6656u));
  }
}

void encode_univ_qkvg_multi4(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const UnivGpuLayer& ly,
    const BufRef& q_buf, const BufRef& k_buf, const BufRef& v_buf, const BufRef& attn_gate,
    std::uint32_t m, const BufRef* prescaled_x, const BufRef* prescaled_unscale) {
  static const bool kNoMulti4 = []() {
    const char* v = std::getenv("OXIL_UNIV_NO_MULTI4");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
  }();
  const bool has_ag = ly.attn_gate_proj.present;
  const bool uniform_q4 = !kNoMulti4 && m >= 3u && m <= 16u &&
      ly.q_proj.bits == 4u && ly.k_proj.bits == 4u && ly.v_proj.bits == 4u &&
      ly.q_proj.gs == 64u && ly.k_proj.gs == 64u && ly.v_proj.gs == 64u &&
      ly.q_proj.is_f16 == ly.k_proj.is_f16 && ly.q_proj.is_f16 == ly.v_proj.is_f16 &&
      ly.q_proj.cols == ly.k_proj.cols && ly.q_proj.cols == ly.v_proj.cols &&
      (ly.q_proj.cols % 64u) == 0u &&
      (ly.q_proj.w.offset % 8u) == 0u && (ly.k_proj.w.offset % 8u) == 0u &&
      (ly.v_proj.w.offset % 8u) == 0u &&
      (!has_ag || (ly.attn_gate_proj.bits == 4u && ly.attn_gate_proj.gs == 64u &&
                   ly.attn_gate_proj.is_f16 == ly.q_proj.is_f16 &&
                   ly.attn_gate_proj.cols == ly.q_proj.cols &&
                   (ly.attn_gate_proj.w.offset % 8u) == 0u));
  if (uniform_q4) {
    QgemmMulti4Target targets[4] = {};
    targets[0] = {ly.q_proj.w, ly.q_proj.s, ly.q_proj.b, q_buf, ly.q_proj.rows};
    targets[1] = {ly.k_proj.w, ly.k_proj.s, ly.k_proj.b, k_buf, ly.k_proj.rows};
    targets[2] = {ly.v_proj.w, ly.v_proj.s, ly.v_proj.b, v_buf, ly.v_proj.rows};
    if (has_ag) {
      targets[3] = {ly.attn_gate_proj.w, ly.attn_gate_proj.s, ly.attn_gate_proj.b,
                    attn_gate, ly.attn_gate_proj.rows};
    }
    if (encode_qgemm_multi4(
            stream, arena, x, targets, m, ly.q_proj.cols, 4u, 64u,
            ly.q_proj.is_f16 ? 2u : 0u, prescaled_x, prescaled_unscale)) {
      return;
    }
  }
  encode_univ_linear(stream, arena, x, ly.q_proj, q_buf, m, prescaled_x, prescaled_unscale);
  encode_univ_linear(stream, arena, x, ly.k_proj, k_buf, m, prescaled_x, prescaled_unscale);
  encode_univ_linear(stream, arena, x, ly.v_proj, v_buf, m, prescaled_x, prescaled_unscale);
  if (has_ag) encode_univ_linear(stream, arena, x, ly.attn_gate_proj, attn_gate, m, prescaled_x, prescaled_unscale);
}

void encode_kv_path_commit(
    OxilCommandStream& stream, const UnivEngineImpl& eng, const UnivSessionSlot& sl,
    std::uint32_t pos_base, const std::uint32_t* commit_idx, std::uint32_t keep) {
  if (keep == 0u || !commit_idx) return;
  const std::uint32_t k_clamped = std::min(keep, 16u);
  bool needs_copy = false;
  for (std::uint32_t d = 0u; d < k_clamped; ++d) {
    if (commit_idx[d] != d) { needs_copy = true; break; }
  }
  if (!needs_copy) return;

  stream.set_pipeline(eng.psos.kv_path_commit);
  for (std::uint32_t li = 0u; li < eng.num_layers; ++li) {
    const auto& ly = eng.layers[li];
    const auto& kv = sl.kv_caches[li];
    UnivKvPathCommitParams p{};
    p.n_kv = eng.num_kv_heads; p.head_dim = eng.head_dim; p.kv_cap = kv.cap; p.pos_base = pos_base;
    p.is_sliding = ly.is_sliding ? 1u : 0u; p.kv_mode = eng.layer_kv_mode(ly); p.keep = k_clamped;
    for (std::uint32_t d = 0u; d < k_clamped; ++d) p.commit_idx[d] = commit_idx[d];
    stream.set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 0);
    stream.set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 1);
    stream.set_bytes(&p, sizeof(p), 2);
    stream.dispatch(MTLSizeMake(1, eng.num_kv_heads, 1), MTLSizeMake(256, 1, 1));
  }
}

void encode_kv_path_commit_indirect(
    OxilCommandStream& stream, const UnivEngineImpl& eng, const UnivSessionSlot& sl,
    const BufRef& ahead_state, std::uint32_t pos_base, bool use_state_pos) {
  stream.set_pipeline(eng.psos.kv_path_commit_indirect);
  for (std::uint32_t li = 0u; li < eng.num_layers; ++li) {
    const auto& ly = eng.layers[li];
    const auto& kv = sl.kv_caches[li];
    UnivKvPathCommitIndirectParams p{
        eng.num_kv_heads, eng.head_dim, kv.cap, pos_base,
        ly.is_sliding ? 1u : 0u, eng.layer_kv_mode(ly), use_state_pos ? 1u : 0u, 0u};
    stream.set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 0);
    stream.set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 1);
    stream.set_buffer(ahead_state, 2);
    stream.set_bytes(&p, sizeof(p), 3);
    stream.dispatch(MTLSizeMake(1, eng.num_kv_heads, 1), MTLSizeMake(256, 1, 1));
  }
}

namespace {
id<MTLBuffer> ensure_shared_u32_buf(
    id<MTLBuffer> __strong& buf, const std::uint32_t* data, std::size_t count, bool& grew) {
  if (!data || count == 0u) return nil;
  const std::size_t bytes = count * sizeof(std::uint32_t);
  if (!buf || buf.length < bytes) {
    id<MTLDevice> dev = OxilContext::instance().device();
    const std::size_t alloc_b = std::max<std::size_t>((bytes + 4095u) & ~std::size_t(4095u), 4096u);
    buf = [dev newBufferWithLength:alloc_b options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("oxil-metal univ: sampling aux buffer allocation failed");
    grew = true;
  }
  std::memcpy(buf.contents, data, bytes);
  return buf;
}
}  // namespace

UnivSampleOut oxil_metal_univ_decode_step_sampled(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    rust::Slice<const std::int8_t> parents, rust::Slice<const UnivSampleRowDesc> rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u || rows.size() != m || (!parents.empty() && parents.size() != m)) {
    throw std::runtime_error("oxil-metal univ: decode_step_sampled invalid dimensions");
  }
  eng.drain_draft_ahead_locked();
  GpuSampleRowDesc host_rows[16] = {};
  for (std::uint32_t r = 0u; r < m; ++r) {
    const auto& s = rows[r];
    auto& d = host_rows[r];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }
  bool grew = false;
  id<MTLBuffer> pen_b = ensure_shared_u32_buf(eng.sample_pen_buf, penalty_words.data(), penalty_words.size(), grew);
  id<MTLBuffer> msk_b = ensure_shared_u32_buf(eng.sample_mask_buf, constraint_mask.data(), constraint_mask.size(), grew);
  if (grew) eng.res_cache.clear();
  UnivSampleOut out{};
  UnivSampleCfg cfg{
      host_rows, m,
      pen_b ? OxilArena::wrap(pen_b, 0u, pen_b.length) : BufRef{}, pen_b ? penalty_stride : 0u,
      msk_b ? OxilArena::wrap(msk_b, 0u, msk_b.length) : BufRef{}, msk_b ? mask_words_per_row : 0u,
      &out};
  eng.run_target_forward(
      token_ids.data(), m, eng.dflash.enabled, false, false, nullptr, nullptr, false,
      parents.empty() ? nullptr : parents.data(), nullptr, &cfg);
  if (m == 1u) eng.active_slot().vocab_win.observe(token_ids[0]);
  return out;
}

UnivTreeKickOut oxil_metal_univ_decode_tree_step_sampled_and_kick_ahead(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    rust::Slice<const std::int8_t> parents, rust::Slice<const UnivSampleRowDesc> rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row,
    std::uint32_t remaining_budget, rust::Slice<const std::uint32_t> eos_ids,
    std::uint32_t draft_block_size, bool sampled_chain) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u || rows.size() != m || parents.size() != m) {
    throw std::runtime_error("oxil-metal univ: decode_tree_step_sampled_and_kick_ahead invalid dimensions");
  }
  GpuSampleRowDesc host_rows[16] = {};
  for (std::uint32_t r = 0u; r < m; ++r) {
    const auto& s = rows[r];
    auto& d = host_rows[r];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }
  bool grew = false;
  id<MTLBuffer> pen_b = ensure_shared_u32_buf(eng.sample_pen_buf, penalty_words.data(), penalty_words.size(), grew);
  id<MTLBuffer> msk_b = ensure_shared_u32_buf(eng.sample_mask_buf, constraint_mask.data(), constraint_mask.size(), grew);
  if (grew) eng.res_cache.clear();

  UnivTreeKickOut out{};
  if (eng.dflash.enabled) {
    UnivSampleCfg scfg{
        host_rows, m,
        pen_b ? OxilArena::wrap(pen_b, 0u, pen_b.length) : BufRef{}, pen_b ? penalty_stride : 0u,
        msk_b ? OxilArena::wrap(msk_b, 0u, msk_b.length) : BufRef{}, msk_b ? mask_words_per_row : 0u,
        nullptr};
    UnivTreeKickCfg kcfg{};
    kcfg.remaining_budget = remaining_budget;
    kcfg.n_eos = static_cast<std::uint32_t>(std::min<std::size_t>(eos_ids.size(), 4u));
    for (std::uint32_t i = 0u; i < kcfg.n_eos; ++i) kcfg.eos_ids[i] = eos_ids[i];
    kcfg.draft_block_size = draft_block_size;
    kcfg.sampled_chain = sampled_chain;
    kcfg.out = &out;
    eng.run_target_forward(
        token_ids.data(), m, true, false, false, nullptr, nullptr, false,
        parents.data(), &kcfg, &scfg);
    return out;
  }

  UnivSampleOut sout{};
  UnivSampleCfg scfg{
      host_rows, m,
      pen_b ? OxilArena::wrap(pen_b, 0u, pen_b.length) : BufRef{}, pen_b ? penalty_stride : 0u,
      msk_b ? OxilArena::wrap(msk_b, 0u, msk_b.length) : BufRef{}, msk_b ? mask_words_per_row : 0u,
      &sout};
  const std::uint32_t pos_base = eng.active_slot().kv_pos;
  eng.run_target_forward(
      token_ids.data(), m, false, false, false, nullptr, nullptr, false,
      parents.data(), nullptr, &scfg);
  std::uint32_t cidx[16] = {}, keep = (remaining_budget > 0u) ? 1u : 0u, acc = 0u, next_a = 0u, hit_eos = 0u;
  if (keep > 0u) {
    cidx[0] = 0u;
    const std::size_t n_eos = std::min<std::size_t>(eos_ids.size(), 4u);
    if (sampled_chain) {
      for (std::uint32_t u = 0u; u < m; ++u) {
        const bool ea = (u + 1u < m) && (u < sout.accepted.size()) && (sout.accepted[u] != 0u);
        next_a = ea ? token_ids[u + 1u] : (u < sout.tokens.size() ? sout.tokens[u] : 0u);
        bool is_eos = false;
        for (std::size_t e = 0u; e < n_eos; ++e) if (next_a == eos_ids[e]) is_eos = true;
        if (is_eos) { hit_eos |= 1u; break; }
        if (keep >= remaining_budget) { hit_eos |= 2u; break; }
        if (ea && keep < 16u) { cidx[keep++] = u + 1u; ++acc; } else break;
      }
    } else {
      std::uint32_t u = 0u;
      for (std::uint32_t step = 0u; step < 16u; ++step) {
        next_a = (u < sout.tokens.size()) ? sout.tokens[u] : 0u;
        bool is_eos = false;
        for (std::size_t e = 0u; e < n_eos; ++e) if (next_a == eos_ids[e]) is_eos = true;
        if (is_eos) { hit_eos |= 1u; break; }
        if (keep >= remaining_budget) { hit_eos |= 2u; break; }
        std::uint32_t matched = 16u;
        for (std::uint32_t c = u + 1u; c < m; ++c) {
          if (parents[c] == static_cast<std::int8_t>(u) && token_ids[c] == next_a) { matched = c; break; }
        }
        if (matched < m && keep < 16u) { cidx[keep++] = matched; ++acc; u = matched; } else break;
      }
    }
  } else { hit_eos = 2u; }
  auto& sl = eng.active_slot();
  if (keep > 0u) {
    eng.stream->begin(); eng.attach_residency(false);
    encode_kv_path_commit(*eng.stream, eng, sl, pos_base, cidx, keep);
    eng.stream->commit_and_wait();
  }
  sl.kv_pos = pos_base + keep;
  for (std::uint32_t i = 0u; i < keep; ++i) sl.vocab_win.observe(token_ids[cidx[i]]);
  if (hit_eos == 0u && keep > 0u) sl.vocab_win.observe(next_a);
  out.keep = keep; out.accepted = acc; out.next_anchor_id = next_a; out.hit_eos = hit_eos; out.kicked_ahead = false;
  for (std::uint32_t i = 0u; i < keep; ++i) out.commit_idx.push_back(cidx[i]);
  return out;
}

}  // namespace oxil::metal
