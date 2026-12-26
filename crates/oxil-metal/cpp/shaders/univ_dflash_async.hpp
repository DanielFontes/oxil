#pragma once

#include <string>

namespace oxil::metal {

// Async Lookahead DFlash-2 GPU-resident acceptance + state-prep + indirect draft kernels.
// Included & concatenated inside `build_univ_dflash_source(...)` (shares `OxilBfT`, `bf_ld`,
// `bf_st`, `bf_or_f16_ld`, `unpack_q_elem`, `EmbedParams`, `UnivDfCtxScatterParams`,
// `UnivDfQkvPrepParams`, `UnivDfAttnParams`, and shared `*_impl` helpers).
inline std::string build_univ_dflash_async_source() {
  return R"(
struct UnivAcceptResult {
  uint keep;
  uint accepted;
  uint next_anchor_id;
  uint hit_eos;
  uint commit_idx[16];
};

struct UnivAcceptParams {
  uint tree_len;
  uint remaining_budget;
  uint n_eos;
  uint pad0;
  uint eos_ids[4];
};

struct UnivDfAheadState {
  uint anchor_id;
  uint kv_pos;
  uint df_ctx_len;
  uint df_write_head;
  uint keep;
  uint skip;
  uint pad0;
  uint pad1;
  uint commit_idx[16];
};

struct UnivDfAheadPrepParams {
  uint pos_base;
  uint df_ctx_len;
  uint df_write_head;
  uint max_ctx;
};

struct UnivDfGatherTapsParams {
  uint width;
  uint keep;
  uint max_keep;
  uint pad0;
  uint commit_idx[16];
};

struct UnivDfGatherTapsIndirectParams {
  uint width;
  uint max_keep;
  uint pad0;
  uint pad1;
};

// GPU greedy tree acceptance (1 TG x 32 thr): walks `tree_tokens[16]`, `tree_parents[16]`,
// `argmax_shared[16]` vs `remaining_budget` and `eos_ids[4]` -> writes `UnivAcceptResult`.
// `hit_eos`: bit 0 = matched EOS id, bit 1 = reached `remaining_budget`.
kernel void univ_accept_tree_greedy(
    const device uint* tree_tokens [[buffer(0)]],
    const device int* tree_parents [[buffer(1)]],
    const device uint* argmax_shared [[buffer(2)]],
    device UnivAcceptResult* out [[buffer(3)]],
    constant UnivAcceptParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0u) return;
  const uint n = min(p.tree_len, 16u);
  for (uint i = 0u; i < 16u; ++i) out->commit_idx[i] = 0u;
  if (n == 0u || p.remaining_budget == 0u) {
    out->keep = 0u;
    out->accepted = 0u;
    out->next_anchor_id = 0u;
    out->hit_eos = 2u;
    return;
  }

  uint u = 0u;
  uint keep = 1u;
  uint accepted = 0u;
  uint next_anchor = 0u;
  uint hit_eos = 0u;
  out->commit_idx[0] = 0u;
  const uint n_eos = min(p.n_eos, 4u);

  for (uint step = 0u; step < 16u; ++step) {
    const uint pred = argmax_shared[u];
    next_anchor = pred;
    bool is_eos = false;
    for (uint e = 0u; e < n_eos; ++e) {
      if (pred == p.eos_ids[e]) is_eos = true;
    }
    if (is_eos) { hit_eos |= 1u; break; }
    if (keep >= p.remaining_budget) { hit_eos |= 2u; break; }
    uint matched = 16u;
    for (uint c = u + 1u; c < n; ++c) {
      if (tree_parents[c] == int(u) && tree_tokens[c] == pred) { matched = c; break; }
    }
    if (matched < n && keep < 16u) {
      out->commit_idx[keep] = matched;
      ++keep;
      ++accepted;
      u = matched;
    } else {
      break;
    }
  }
  out->keep = keep;
  out->accepted = accepted;
  out->next_anchor_id = next_anchor;
  out->hit_eos = hit_eos;
}

// GPU exact Leviathan linear-chain acceptance for sampled (`temp > 0`) speculative decode.
// `sampled_tokens[u]` = exact residual draw (or tail bonus draw); `sampled_accepted[u]` = 1 when
// `tree_tokens[u + 1]` passed Leviathan acceptance `u_acc < p(draft)`.
kernel void univ_accept_chain_sampled(
    const device uint* tree_tokens [[buffer(0)]],
    const device uint* sampled_tokens [[buffer(1)]],
    const device uint* sampled_accepted [[buffer(2)]],
    device UnivAcceptResult* out [[buffer(3)]],
    constant UnivAcceptParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0u) return;
  const uint n = min(p.tree_len, 16u);
  for (uint i = 0u; i < 16u; ++i) out->commit_idx[i] = 0u;
  if (n == 0u || p.remaining_budget == 0u) {
    out->keep = 0u;
    out->accepted = 0u;
    out->next_anchor_id = 0u;
    out->hit_eos = 2u;
    return;
  }

  uint keep = 1u;
  uint accepted = 0u;
  uint next_anchor = sampled_tokens[0];
  uint hit_eos = 0u;
  out->commit_idx[0] = 0u;
  const uint n_eos = min(p.n_eos, 4u);

  for (uint u = 0u; u < n; ++u) {
    const bool edge_acc = (u + 1u < n) && (sampled_accepted[u] != 0u);
    const uint emitted = edge_acc ? tree_tokens[u + 1u] : sampled_tokens[u];
    next_anchor = emitted;
    bool is_eos = false;
    for (uint e = 0u; e < n_eos; ++e) {
      if (emitted == p.eos_ids[e]) is_eos = true;
    }
    if (is_eos) { hit_eos |= 1u; break; }
    if (keep >= p.remaining_budget) { hit_eos |= 2u; break; }
    if (edge_acc && keep < 16u) {
      out->commit_idx[keep] = u + 1u;
      ++keep;
      ++accepted;
    } else {
      break;
    }
  }
  out->keep = keep;
  out->accepted = accepted;
  out->next_anchor_id = next_anchor;
  out->hit_eos = hit_eos;
}

// Prepares GPU-side DFlash-2 lookahead state from `UnivAcceptResult` + previous ring/KV state.
// Grid: {1, 1, 1}, TG: {32, 1, 1}. Sets `skip = 1` if `hit_eos != 0 || keep == 0`.
kernel void univ_df_ahead_prep(
    const device UnivAcceptResult* res [[buffer(0)]],
    device UnivDfAheadState* out [[buffer(1)]],
    constant UnivDfAheadPrepParams& p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (lane < 16u) out->commit_idx[lane] = res->commit_idx[lane];
  if (lane == 0u) {
    const uint keep = min(res->keep, 16u);
    const uint skip = (res->hit_eos != 0u || keep == 0u) ? 1u : 0u;
    const uint max_ctx = max(p.max_ctx, 1u);
    out->anchor_id = res->next_anchor_id;
    out->kv_pos = p.pos_base + keep;
    out->df_ctx_len = min(max_ctx, p.df_ctx_len + keep);
    out->df_write_head = (p.df_write_head + keep) % max_ctx;
    out->keep = keep;
    out->skip = skip;
    out->pad0 = 0u;
    out->pad1 = 0u;
  }
}

// Gathers `tap_buf[commit_idx[0..keep-1]]` and zero-pads `[keep..max_keep-1]`.
// Grid: {(width + 255) / 256, max_keep, 1}, TG: {256, 1, 1}.
kernel void univ_df_gather_taps(
    const device OxilBfT* src [[buffer(0)]],
    device OxilBfT* dst [[buffer(1)]],
    constant UnivDfGatherTapsParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (row >= p.max_keep || c >= p.width) return;
  const size_t d_idx = size_t(row) * size_t(p.width) + size_t(c);
  dst[d_idx] = (row < p.keep)
      ? src[size_t(p.commit_idx[row]) * size_t(p.width) + size_t(c)]
      : bf_st(0.0f);
}

// Indirect tap gather driven by `UnivDfAheadState` (early-returns if `ahead.skip != 0`).
// Grid: {(width + 255) / 256, max_keep, 1}, TG: {256, 1, 1}.
kernel void univ_df_gather_taps_indirect(
    const device OxilBfT* src [[buffer(0)]],
    device OxilBfT* dst [[buffer(1)]],
    const device UnivDfAheadState* ahead [[buffer(2)]],
    constant UnivDfGatherTapsIndirectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (ahead->skip != 0u) return;
  const uint row = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (row >= p.max_keep || c >= p.width) return;
  const size_t d_idx = size_t(row) * size_t(p.width) + size_t(c);
  const uint keep = min(ahead->keep, 16u);
  dst[d_idx] = (row < keep)
      ? src[size_t(ahead->commit_idx[row]) * size_t(p.width) + size_t(c)]
      : bf_st(0.0f);
}

// Indirect context KV scatter into circular ring buffer `[n_kv, max_ctx, 128]`.
// Grid: {1, 2 * n_kv, max_keep}, TG: {32, 1, 1}.
kernel void univ_df_ctx_kv_scatter_indirect(
    const device OxilBfT* k_in [[buffer(0)]],
    const device OxilBfT* v_in [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]],
    device OxilBfT* ring_k [[buffer(3)]],
    device OxilBfT* ring_v [[buffer(4)]],
    const device UnivDfAheadState* ahead [[buffer(5)]],
    constant UnivDfCtxScatterParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (ahead->skip != 0u) return;
  const uint keep = ahead->keep;
  if (tgp.z >= keep) return;
  const uint prev_wh = (ahead->df_write_head + p.max_ctx - (keep % p.max_ctx)) % p.max_ctx;
  const int start_pos = int(ahead->kv_pos - keep);
  univ_df_ctx_kv_scatter_impl(k_in, v_in, k_norm, ring_k, ring_v, p, prev_wh, start_pos, tgp, lane);
}

// Indirect DFlash-2 draft block embed `[ahead.anchor_id, mask_id * (block_size - 1)]`.
// Grid: {1, block_size, 1}, TG: {256, 1, 1}.
kernel void univ_df_embed_indirect(
    const device uint8_t* w [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device OxilBfT* out [[buffer(3)]],
    const device UnivDfAheadState* ahead [[buffer(4)]],
    constant EmbedParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (ahead->skip != 0u) return;
  const uint slot = tgp.y;
  if (slot >= p.block_size) return;
  const uint tok_id = (slot == 0u) ? ahead->anchor_id : p.mask_id;
  const bool f16 = (p.is_f16 != 0u);
  device OxilBfT* dst = out + size_t(slot) * size_t(p.H);
  if (p.bits == 0u) {
    const device ushort* src = reinterpret_cast<const device ushort*>(w) + size_t(tok_id) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) dst[c] = bf_st(bf_or_f16_ld(src[c], f16));
  } else {
    const size_t row_bytes = size_t(p.H) * size_t(p.bits) / 8u;
    const size_t n_groups = size_t(p.H / p.gs);
    const device uint8_t* wr = w + size_t(tok_id) * row_bytes;
    const device ushort* sr = scales + size_t(tok_id) * n_groups;
    const device ushort* br = biases + size_t(tok_id) * n_groups;
    for (uint c = tid; c < p.H; c += 256u) {
      const uint g = c / p.gs;
      const float q = float(unpack_q_elem(wr, c, p.bits));
      dst[c] = bf_st(fma(q, bf_or_f16_ld(sr[g], f16), bf_or_f16_ld(br[g], f16)));
    }
  }
}

// Indirect in-place Q/K RMSNorm + split-half RoPE at offset = `ahead.kv_pos`.
// Grid: {1, n_q + n_kv, blk_len}, TG: {32, 1, 1}.
kernel void univ_df_qk_prep_indirect(
    device OxilBfT* q_buf [[buffer(0)]],
    device OxilBfT* k_buf [[buffer(1)]],
    const device ushort* q_norm [[buffer(2)]],
    const device ushort* k_norm [[buffer(3)]],
    const device UnivDfAheadState* ahead [[buffer(4)]],
    constant UnivDfQkvPrepParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (ahead->skip != 0u) return;
  univ_df_qk_prep_impl(q_buf, k_buf, q_norm, k_norm, p, int(ahead->kv_pos), tgp, lane);
}

// Indirect 2x2 zero-spill MMA Non-causal DFlash-2 Ring + Block Attention (`ahead.df_ctx_len`,
// `ahead.df_write_head`). Grid: {1, (blk_len * gqa + 15) / 16, n_kv}, TG: {128, 1, 1}.
kernel void univ_df_ring_attn_mma_indirect(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device OxilBfT* ring_k [[buffer(1)]],
    const device OxilBfT* ring_v [[buffer(2)]],
    const device OxilBfT* blk_k [[buffer(3)]],
    const device OxilBfT* blk_v [[buffer(4)]],
    device OxilBfT* out [[buffer(5)]],
    const device UnivDfAheadState* ahead [[buffer(6)]],
    constant UnivDfAttnParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (ahead->skip != 0u) return;
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[4 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[16 * 32];
  alignas(16) threadgroup float diag_m[2 * 64];
  threadgroup atomic_uint need_rescale_s[2];
  univ_df_ring_attn_mma_impl(
      q_buf, ring_k, ring_v, blk_k, blk_v, out, p,
      ahead->df_ctx_len, ahead->df_write_head,
      tgp, sg, lane, KV_s, S_s, P_s, diag_m, need_rescale_s);
}
)";
}

}  // namespace oxil::metal
