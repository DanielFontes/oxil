#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

void UnivEngineImpl::drain_draft_ahead_locked() {
  dflash.ahead_pending = false;
  if (stream_tail) stream_tail->wait_and_check_committed();
}

void UnivEngineImpl::finish_kick_stage1_locked(
    UnivSessionSlot& sl,
    const std::uint32_t* tokens,
    const std::int8_t* parents,
    std::uint32_t m,
    std::uint32_t pos_base,
    const BufRef& tok_ref,
    const BufRef& argmax_shared,
    const UnivTreeKickCfg& cfg) {
  auto* par32 = static_cast<std::int32_t*>(arena->shared_ptr(256u));
  for (std::uint32_t i = 0u; i < 16u; ++i) {
    par32[i] = (i < m) ? (parents ? static_cast<std::int32_t>(parents[i]) : static_cast<std::int32_t>(i) - 1) : -1;
  }
  if (sl.df_ctx_len > 0u && sl.df_ctx_pos != static_cast<std::int32_t>(pos_base)) {
    sl.df_ctx_len = 0u; sl.df_write_head = 0u; sl.df_ctx_pos = static_cast<std::int32_t>(pos_base);
  }
  stream->barrier();
  UnivAcceptParamsHost acp{
      m, cfg.remaining_budget, std::min(cfg.n_eos, 4u), 0u,
      {cfg.eos_ids[0], cfg.eos_ids[1], cfg.eos_ids[2], cfg.eos_ids[3]}};
  const BufRef acc_res = OxilArena::wrap(dflash.accept_res_buf, 0u, 256u);
  const BufRef ah_state = OxilArena::wrap(dflash.ahead_state_buf, 0u, 256u);
  if (cfg.sampled_chain) {
    stream->set_pipeline(psos.accept_chain_sampled);
    stream->set_buffer(tok_ref, 0); stream->set_buffer(argmax_shared, 1);
    stream->set_buffer(arena->shared_ref(128u, std::uint64_t(m) * 4ULL), 2);
    stream->set_buffer(acc_res, 3); stream->set_bytes(&acp, sizeof(acp), 4);
  } else {
    stream->set_pipeline(psos.accept_tree_greedy);
    stream->set_buffer(tok_ref, 0); stream->set_buffer(arena->shared_ref(256u, 64u), 1);
    stream->set_buffer(argmax_shared, 2); stream->set_buffer(acc_res, 3);
    stream->set_bytes(&acp, sizeof(acp), 4);
  }
  stream->dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
  stream->barrier();

  UnivDfAheadPrepParamsHost prp{pos_base, sl.df_ctx_len, sl.df_write_head, dflash.max_ctx};
  stream->set_pipeline(psos.df_ahead_prep);
  stream->set_buffer(acc_res, 0); stream->set_buffer(ah_state, 1); stream->set_bytes(&prp, sizeof(prp), 2);
  stream->dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));

  // Commit Stage 1 async, immediately kick Stage 2 on GPU, then wait ONLY on Stage 1!
  stream->commit_signal_m3();
  const std::uint32_t kb = std::clamp(cfg.draft_block_size, 2u, std::min(dflash.block_size, 32u));
  kick_draft_ahead_tail(sl, pos_base, m, kb);
  stream->wait_and_check_committed();

  UnivAcceptResultHost res{};
  std::memcpy(&res, dflash.accept_res_buf.contents, sizeof(res));
  const std::uint32_t keep = std::min(res.keep, m);
  sl.kv_pos = pos_base + keep;
  dflash.last_tap_tokens = 0u;
  for (std::uint32_t i = 0u; i < keep; ++i) {
    sl.vocab_win.observe(tokens[std::min(res.commit_idx[i], m - 1u)]);
  }
  if (res.hit_eos == 0u && keep > 0u) sl.vocab_win.observe(res.next_anchor_id);

  auto& ko = *cfg.out;
  ko.keep = keep; ko.accepted = res.accepted;
  ko.next_anchor_id = res.next_anchor_id; ko.hit_eos = res.hit_eos;
  ko.commit_idx.clear(); ko.commit_idx.reserve(keep);
  for (std::uint32_t i = 0u; i < keep; ++i) ko.commit_idx.push_back(res.commit_idx[i]);
  if (res.hit_eos != 0u || keep == 0u) {
    drain_draft_ahead_locked();
    ko.kicked_ahead = false;
  } else {
    sl.df_ctx_len = std::min(dflash.max_ctx, sl.df_ctx_len + keep);
    sl.df_write_head = (sl.df_write_head + keep) % dflash.max_ctx;
    sl.df_ctx_pos = static_cast<std::int32_t>(pos_base + keep);
    dflash.ahead_pending = true; dflash.ahead_slot_id = sl.slot_id;
    dflash.ahead_anchor = res.next_anchor_id; dflash.ahead_kv_pos = sl.kv_pos;
    dflash.ahead_block = kb;
    ko.kicked_ahead = true;
  }
}

void UnivEngineImpl::kick_draft_ahead_tail(
    UnivSessionSlot& sl, std::uint32_t pos_base, std::uint32_t max_keep, std::uint32_t block_size) {
  @autoreleasepool {
    if (!dflash.enabled || !stream_tail || !tail_arena) return;
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u));
    const std::uint32_t S = B - 1u, H = dflash.hidden_size;
    const std::uint32_t tap_w = static_cast<std::uint32_t>(dflash.target_layer_ids.size()) * hidden_size;

    struct TailGuard {
      OxilCommandStream* s; bool armed = true;
      ~TailGuard() { if (armed && s) s->abort(); }
    } guard{stream_tail.get()};

    id<MTLEvent> m3_ev = nil;
    std::uint64_t m3_val = 0ULL;
    const bool has_m3_ev = !stream_tail->using_metal4() && stream->pending_m3_event(&m3_ev, &m3_val);
    stream_tail->begin(/*retained=*/true, has_m3_ev ? m3_ev : nil, has_m3_ev ? m3_val : 0ULL);
    UnivSessionSlot* sl_ptr = &sl;
    attach_residency_on(*stream_tail, &sl_ptr, 1u, true);
    if (stream_tail->using_metal4()) stream_tail->barrier_queue_dispatch();

    tail_arena->reset_scratch();
    const BufRef ah_state = OxilArena::wrap(dflash.ahead_state_buf, 0u, 256u);
    const BufRef gathered_taps = tail_arena->alloc_scratch(std::uint64_t(max_keep) * tap_w * 2ULL);

    encode_kv_path_commit_indirect(*stream_tail, *this, sl, ah_state, pos_base, /*use_state_pos=*/true);
    {
      UnivDfGatherTapsIndirectParamsHost gp{tap_w, max_keep, 0u, 0u};
      stream_tail->set_pipeline(psos.df_gather_taps_indirect);
      stream_tail->set_buffer(OxilArena::wrap(dflash.tap_buf, 0u, dflash.tap_buf.length), 0);
      stream_tail->set_buffer(gathered_taps, 1); stream_tail->set_buffer(ah_state, 2);
      stream_tail->set_bytes(&gp, sizeof(gp), 3);
      stream_tail->dispatch(MTLSizeMake((tap_w + 255u) / 256u, max_keep, 1), MTLSizeMake(256, 1, 1));
    }
    stream_tail->barrier();

    encode_scatter_dflash_taps_ex(
        *stream_tail, *tail_arena, sl, gathered_taps, max_keep, static_cast<std::int32_t>(pos_base), &ah_state);
    const BufRef out_tail = OxilArena::wrap(dflash.ahead_hidden_buf, 0u, std::uint64_t(S) * H * 2ULL);
    encode_dflash_layers(*stream_tail, *tail_arena, *this, sl, 0u, B, out_tail, &ah_state, false);

    if (stream_tail->using_metal4()) { stream_tail->wait_for(*stream); stream_tail->commit(); }
    else { stream_tail->commit_signal_m3(); }
    guard.armed = false;
  }
}

UnivDraftLatticeOut UnivEngineImpl::finish_draft_ahead_lattice(
    std::uint32_t anchor_id, std::uint32_t block_size) {
  @autoreleasepool {
    if (!dflash.enabled) throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u));
    auto& sl = active_slot();
    const bool hit = dflash.ahead_pending && dflash.ahead_slot_id == sl.slot_id &&
        dflash.ahead_anchor == anchor_id && dflash.ahead_kv_pos == sl.kv_pos &&
        dflash.ahead_block == B && logits_cap_rows >= B && stream_tail != nullptr;
    if (!hit) { drain_draft_ahead_locked(); return run_dflash_draft_lattice(anchor_id, B); }

    const std::uint32_t S = B - 1u, H = dflash.hidden_size;
    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(S) * 4ULL);
    const BufRef normed_tail = OxilArena::wrap(dflash.ahead_hidden_buf, 0u, std::uint64_t(S) * H * 2ULL);
    const UnivVocabTier tier = (lm_head.bits > 0u) ? sl.vocab_win.select_tier(vocab_size, anchor_id)
                                                   : UnivVocabTier{0u, 0u, vocab_size};
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } } guard{stream.get()};

    id<MTLEvent> m3_ev = nil;
    std::uint64_t m3_val = 0ULL;
    const bool has_m3_ev = !stream->using_metal4() && stream_tail->pending_m3_event(&m3_ev, &m3_val);
    stream->begin(/*retained=*/true, has_m3_ev ? m3_ev : nil, has_m3_ev ? m3_val : 0ULL);
    attach_residency(true);
    if (stream->using_metal4()) stream->barrier_queue_dispatch();

    const bool head_pre = !OxilContext::instance().caps().has_metal32_bfloat && (S > 2u) &&
        (univ_use_dflash_selector(*this, S) || lm_head.bits == 0u);
    BufRef hx_mma{}, hx_un{};
    if (head_pre) {
      const std::uint32_t s_pad = (S + 7u) & ~7u;
      hx_mma = arena->alloc_scratch(static_cast<std::uint64_t>(s_pad) * H * 2ULL);
      hx_un = arena->alloc_scratch(static_cast<std::uint64_t>(s_pad) * 4ULL);
      encode_prescale_x(*stream, normed_tail, hx_mma, hx_un, S, H, false);
      stream->barrier();
    }
    encode_dflash_head_and_select(
        *stream, *arena, *this, normed_tail, anchor_id, B, tier.out_n, tier.prefix_rows,
        tier.tail_start, argmax_shared, head_pre ? &hx_mma : nullptr, head_pre ? &hx_un : nullptr);
    if (stream->using_metal4()) stream->wait_for(*stream_tail);
    stream->commit_and_wait(); guard.armed = false;
    drain_draft_ahead_locked();
    return read_dflash_lattice_out(*this, B);
  }
}

UnivDraftLatticeOut UnivEngineImpl::commit_tree_and_draft_lattice(
    const std::uint32_t* commit_idx, std::uint32_t keep, std::uint32_t anchor_id, std::uint32_t block_size) {
  @autoreleasepool {
    if (!dflash.enabled) throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    drain_draft_ahead_locked();
    if (keep == 0u || keep > 16u || keep > dflash.last_tap_tokens) {
      throw std::runtime_error("oxil-metal univ: invalid commit_idx length for commit_tree_and_draft_lattice");
    }
    for (std::uint32_t i = 0u; i < keep; ++i) {
      if (commit_idx[i] >= dflash.last_tap_tokens) throw std::runtime_error("oxil-metal univ: commit_idx OOB");
    }
    auto& sl = active_slot();
    ensure_slot_dflash_ring(sl);
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u)), S = B - 1u;
    ensure_logits_buf(B);
    const std::uint32_t pos_base = static_cast<std::uint32_t>(dflash.last_tap_start_pos);
    sl.kv_pos = pos_base + keep;

    bool needs_compact = false;
    for (std::uint32_t d = 0u; d < keep; ++d) { if (commit_idx[d] != d) { needs_compact = true; break; } }

    struct DualGuard {
      OxilCommandStream* s0; OxilCommandStream* s1; bool a0 = false, a1 = false;
      ~DualGuard() { if (a0 && s0) s0->abort(); if (a1 && s1) s1->abort(); }
    } guard{stream.get(), stream_tail.get()};

    UnivSessionSlot* sl_ptr = &sl;
    bool tail_kicked = false;
    if (needs_compact && stream_tail) {
      stream_tail->begin(/*retained=*/true); guard.a1 = true;
      attach_residency_on(*stream_tail, &sl_ptr, 1u, true);
      encode_kv_path_commit(*stream_tail, *this, sl, pos_base, commit_idx, keep);
      stream_tail->commit(); tail_kicked = true;
    }

    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(S) * 4ULL);
    const BufRef normed_tail = arena->alloc_scratch(std::uint64_t(S) * dflash.hidden_size * 2ULL);
    const bool head_pre = !OxilContext::instance().caps().has_metal32_bfloat && (S > 2u) &&
        (univ_use_dflash_selector(*this, S) || lm_head.bits == 0u);
    const UnivVocabTier tier = (lm_head.bits > 0u) ? sl.vocab_win.select_tier(vocab_size, anchor_id)
                                                   : UnivVocabTier{0u, 0u, vocab_size};
    stream->begin(/*retained=*/tail_kicked); guard.a0 = true;
    attach_residency(true);
    if (needs_compact && !tail_kicked) encode_kv_path_commit(*stream, *this, sl, pos_base, commit_idx, keep);

    BufRef tap_src = OxilArena::wrap(dflash.tap_buf, 0u, dflash.tap_buf.length);
    if (needs_compact) {
      const std::uint32_t tap_w = static_cast<std::uint32_t>(dflash.target_layer_ids.size()) * hidden_size;
      const BufRef gathered = arena->alloc_scratch(std::uint64_t(keep) * tap_w * 2ULL);
      UnivDfGatherTapsParamsHost gp{};
      gp.width = tap_w; gp.keep = keep; gp.max_keep = keep;
      for (std::uint32_t i = 0u; i < keep; ++i) gp.commit_idx[i] = commit_idx[i];
      stream->set_pipeline(psos.df_gather_taps);
      stream->set_buffer(tap_src, 0); stream->set_buffer(gathered, 1); stream->set_bytes(&gp, sizeof(gp), 2);
      stream->dispatch(MTLSizeMake((tap_w + 255u) / 256u, keep, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
      tap_src = gathered;
    }
    encode_scatter_dflash_taps_ex(*stream, *arena, sl, tap_src, keep, dflash.last_tap_start_pos);
    dflash.last_tap_tokens = 0u;

    BufRef hx_mma{}, hx_un{};
    encode_dflash_layers(*stream, *arena, *this, sl, anchor_id, B, normed_tail, nullptr, head_pre, &hx_mma, &hx_un);
    encode_dflash_head_and_select(
        *stream, *arena, *this, normed_tail, anchor_id, B, tier.out_n, tier.prefix_rows,
        tier.tail_start, argmax_shared, head_pre ? &hx_mma : nullptr, head_pre ? &hx_un : nullptr);
    stream->commit_and_wait(); guard.a0 = false;
    if (tail_kicked) { stream_tail->wait_and_check_committed(); guard.a1 = false; }
    return read_dflash_lattice_out(*this, B);
  }
}

UnivTreeKickOut oxil_metal_univ_decode_tree_step_and_kick_ahead(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    rust::Slice<const std::int8_t> parents, std::uint32_t remaining_budget,
    rust::Slice<const std::uint32_t> eos_ids, std::uint32_t draft_block_size) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u || parents.size() != m) {
    throw std::runtime_error("oxil-metal univ: decode_tree_step_and_kick_ahead requires 1..=16 matching inputs");
  }
  UnivTreeKickOut out{};
  if (eng.dflash.enabled && eng.lm_head.bits > 0u) {
    UnivTreeKickCfg cfg{};
    cfg.remaining_budget = remaining_budget;
    cfg.n_eos = static_cast<std::uint32_t>(std::min<std::size_t>(eos_ids.size(), 4u));
    for (std::uint32_t i = 0u; i < cfg.n_eos; ++i) cfg.eos_ids[i] = eos_ids[i];
    cfg.draft_block_size = draft_block_size; cfg.out = &out;
    eng.run_target_forward(token_ids.data(), m, true, false, false, nullptr, nullptr, false, parents.data(), &cfg);
    return out;
  }
  std::uint32_t am[16] = {}, cidx[16] = {};
  const std::uint32_t pos_base = eng.active_slot().kv_pos;
  eng.run_target_forward(token_ids.data(), m, eng.dflash.enabled, false, false, nullptr, am, false, parents.data());
  std::uint32_t u = 0u, keep = (remaining_budget > 0u) ? 1u : 0u, acc = 0u, next_a = 0u, hit_eos = 0u;
  if (keep > 0u) {
    cidx[0] = 0u;
    for (std::uint32_t step = 0u; step < 16u; ++step) {
      next_a = am[u];
      bool is_eos = false;
      for (std::size_t e = 0u; e < std::min<std::size_t>(eos_ids.size(), 4u); ++e) if (next_a == eos_ids[e]) is_eos = true;
      if (is_eos) { hit_eos |= 1u; break; }
      if (keep >= remaining_budget) { hit_eos |= 2u; break; }
      std::uint32_t matched = 16u;
      for (std::uint32_t c = u + 1u; c < m; ++c) {
        if (parents[c] == static_cast<std::int8_t>(u) && token_ids[c] == next_a) { matched = c; break; }
      }
      if (matched < m && keep < 16u) { cidx[keep++] = matched; ++acc; u = matched; } else break;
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

UnivDraftLatticeOut oxil_metal_univ_dflash_finish_ahead_lattice(
    std::uint64_t handle, std::uint32_t anchor_id, std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.finish_draft_ahead_lattice(anchor_id, block_size);
}

UnivDraftLatticeOut oxil_metal_univ_dflash_commit_tree_and_draft_lattice(
    std::uint64_t handle, rust::Slice<const std::uint32_t> commit_idx,
    std::uint32_t anchor_id, std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.commit_tree_and_draft_lattice(
      commit_idx.data(), static_cast<std::uint32_t>(commit_idx.size()), anchor_id, block_size);
}

void oxil_metal_univ_dflash_cancel_ahead(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  eng.drain_draft_ahead_locked();
}

}  // namespace oxil::metal
