#pragma once

#include <cstdint>
#include <string>

namespace oxil::metal {

// Host + device KV head byte stride (16B aligned for BF16 & q4_gs32_zpf16; exact 72B for legacy TQ4 D=128).
// 0 = BF16 (2*D), 1 = TQ4 sym (D/2 + (D/32)*2), 2 = q4_gs32_zpf16 asym (align16(D/2 + (D/32)*4)).
inline constexpr std::uint32_t univ_kv_head_bytes(
    std::uint32_t head_dim, std::uint32_t kv_mode) noexcept {
  if (kv_mode == 0u) return head_dim * 2u;
  if (kv_mode == 1u) return (head_dim >> 1u) + (head_dim >> 5u) * 2u;
  return (((head_dim >> 1u) + (head_dim >> 5u) * 4u) + 15u) & ~15u;
}

// Host ABI mirrors (16B aligned; UnivKvAheadState matches UnivDfAheadState in univ_dflash_async.hpp!).
struct alignas(16) UnivKvPathCommitParams {
  std::uint32_t n_kv = 0u, head_dim = 128u, kv_cap = 0u, pos_base = 0u;
  std::uint32_t is_sliding = 0u, kv_mode = 0u, keep = 0u, pad0 = 0u;
  std::uint32_t commit_idx[16] = {};
};
static_assert(sizeof(UnivKvPathCommitParams) == 96u, "UnivKvPathCommitParams must be 96B");

struct alignas(16) UnivKvAheadState {
  std::uint32_t anchor_id = 0u, kv_pos = 0u, df_ctx_len = 0u, df_write_head = 0u;
  std::uint32_t keep = 0u, skip = 0u, pad0 = 0u, pad1 = 0u;
  std::uint32_t commit_idx[16] = {};
};
static_assert(sizeof(UnivKvAheadState) == 96u, "UnivKvAheadState must match UnivDfAheadState (96B)");

struct alignas(16) UnivKvPathCommitIndirectParams {
  std::uint32_t n_kv = 0u, head_dim = 128u, kv_cap = 0u, pos_base = 0u;
  std::uint32_t is_sliding = 0u, kv_mode = 0u, use_state_pos = 0u, pad0 = 0u;
};
static_assert(sizeof(UnivKvPathCommitIndirectParams) == 32u, "UnivKvPathCommitIndirectParams must be 32B");

// Shared MSL KV quant/dequant helpers (BF16 / TQ4 sym / q4_gs32_zpf16 asym) + bit-exact gate epilogue.
// Strictly MTLMathModeFast (-ffinite-math-only) safe: zero subnormals, zero non-finite intrinsics.
inline std::string build_univ_kv_q4_common() {
  return R"(
inline uint univ_kv_head_bytes(uint head_dim, uint kv_mode) {
  if (kv_mode == 0u) return head_dim * 2u;
  if (kv_mode == 1u) return (head_dim >> 1u) + (head_dim >> 5u) * 2u;
  return (((head_dim >> 1u) + (head_dim >> 5u) * 4u) + 15u) & ~15u;
}

inline OxilBfT oxil_attn_out_st(
    float raw_val, const device OxilBfT* attn_gate, size_t off, uint has_attn_gate) {
  const OxilBfT base_b = bf_st(raw_val);
  if (has_attn_gate == 0u) return base_b;
  return bf_st(bf_ld(base_b) * oxil_sigmoid(bf_ld(attn_gate[off])));
}

// Symmetric TQ4 per-32-dim quantize (kv_mode == 1): [D/2 nibbles][D/32 half scales].
inline void quantize_tq4_head(const thread float* vals, device uint8_t* dst, uint head_dim, uint lane) {
  const uint n_blks = head_dim >> 5u;
  device half* sc_out = reinterpret_cast<device half*>(dst + (head_dim >> 1u));
  for (uint b = 0u; b < n_blks; ++b) {
    const float v = vals[b];
    const float amax = simd_max(metal::abs(v));
    const float sc = (amax > 4.3e-4f) ? metal::min(amax * (1.0f / 7.0f), 65504.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) sc_out[b] = half(sc);
    const uint lo = uint(int(metal::clamp(metal::rint(v * inv_sc), -7.0f, 7.0f)) + 8) & 0xFu;
    const uint hi = simd_shuffle_down(lo, 1u);
    if ((lane & 1u) == 0u) dst[b * 16u + (lane >> 1u)] = uint8_t(lo | (hi << 4u));
  }
}

// Asymmetric q4_gs32_zpf16 per-32-dim quantize (kv_mode == 2): [D/2 nibbles][D/32 half2(sc, zp)].
inline void quantize_q4_asym_head(const thread float* vals, device uint8_t* dst, uint head_dim, uint lane) {
  const uint n_blks = head_dim >> 5u;
  device half2* sp_out = reinterpret_cast<device half2*>(dst + (head_dim >> 1u));
  for (uint b = 0u; b < n_blks; ++b) {
    const float v = vals[b];
    const float low = simd_min(v), high = simd_max(v);
    // Normal FP16 scale min (>= 2^-14 = 6.103515625e-5f) and >= |low|/60000 so zp_h never overflows FP16.
    const float sc_min = metal::max(6.103515625e-5f, metal::abs(low) * (1.0f / 60000.0f));
    const half sc_h = half(metal::clamp(metal::max((high - low) * (1.0f / 15.0f), sc_min), sc_min, 65504.0f));
    const float sc_f = float(sc_h);
    const half zp_h = half(metal::clamp(low / sc_f, -65504.0f, 65504.0f));
    if (lane == 0u) sp_out[b] = half2(sc_h, zp_h);
    const uint lo = uint(metal::clamp(metal::rint(v / sc_f - float(zp_h)), 0.0f, 15.0f)) & 0xFu;
    const uint hi = simd_shuffle_down(lo, 1u);
    if ((lane & 1u) == 0u) dst[b * 16u + (lane >> 1u)] = uint8_t(lo | (hi << 4u));
  }
}

// Normal-range unpack of 8 signed TQ4 nibbles [-8..+7] from 1 uint32 (zero FP16 subnormals).
inline void unpack_tq4_w4(uint32_t w4, half sc, thread half4& out0, thread half4& out1) {
  const half2 n04 = as_type<half2>((w4 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n15 = as_type<half2>(((w4 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n26 = as_type<half2>(((w4 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n37 = as_type<half2>(((w4 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  out0 = half4(n04.x, n15.x, n26.x, n37.x) * sc;
  out1 = half4(n04.y, n15.y, n26.y, n37.y) * sc;
}

// Exact FP32-safe normal-range unpack of 8 unsigned q4_gs32_zpf16 nibbles [0..15] from 1 uint32.
inline void unpack_q4_asym_w4(uint32_t w4, float sc, float bias, thread float4& out0, thread float4& out1) {
  const half2 n04 = as_type<half2>((w4 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
  const half2 n15 = as_type<half2>(((w4 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
  const half2 n26 = as_type<half2>(((w4 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
  const half2 n37 = as_type<half2>(((w4 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
  out0 = fma(float4(n04.x, n15.x, n26.x, n37.x), sc, bias);
  out1 = fma(float4(n04.y, n15.y, n26.y, n37.y), sc, bias);
}

inline float load_kv_elem(const device uint8_t* head_ptr, uint d, uint head_dim, uint kv_mode) {
  if (kv_mode == 0u) return bf_ld(reinterpret_cast<const device OxilBfT*>(head_ptr)[d]);
  const uint blk = d >> 5u, off = d & 31u;
  const uint byte_v = uint(head_ptr[blk * 16u + (off >> 1u)]);
  const uint unib = ((off & 1u) == 0u) ? (byte_v & 0xFu) : (byte_v >> 4u);
  if (kv_mode == 1u) {
    return float(int(unib) - 8) * float(reinterpret_cast<const device half*>(head_ptr + (head_dim >> 1u))[blk]);
  }
  const half2 sp = reinterpret_cast<const device half2*>(head_ptr + (head_dim >> 1u))[blk];
  const float sc = float(sp.x);
  return fma(float(unib), sc, float(sp.y) * sc);
}
)";
}

// Kernels for in-place tree-path KV compaction (BF16 / TQ4 / q4_gs32_zpf16, full or SWA ring).
inline std::string build_univ_kv_commit_kernels() {
  return R"(
struct UnivKvPathCommitParams {
  uint n_kv, head_dim, kv_cap, pos_base, is_sliding, kv_mode, keep, pad0, commit_idx[16];
};
struct UnivKvAheadState {
  uint anchor_id, kv_pos, df_ctx_len, df_write_head, keep, skip, pad0, pad1, commit_idx[16];
};
struct UnivKvPathCommitIndirectParams {
  uint n_kv, head_dim, kv_cap, pos_base, is_sliding, kv_mode, use_state_pos, pad0;
};

inline void univ_kv_copy_slot_u32(
    device uint8_t* kh, device uint8_t* vh, uint s_pos, uint d_pos,
    uint kv_cap, uint is_sliding, bool pow2_slide, uint kv_mask, uint hb, uint hb_u32, uint tid) {
  const uint s_slot = pow2_slide ? (s_pos & kv_mask) : ((is_sliding != 0u) ? (s_pos % kv_cap) : s_pos);
  const uint d_slot = pow2_slide ? (d_pos & kv_mask) : ((is_sliding != 0u) ? (d_pos % kv_cap) : d_pos);
  if (s_slot == d_slot) return;
  const device uint32_t* ks = reinterpret_cast<const device uint32_t*>(kh + size_t(s_slot) * size_t(hb));
  device uint32_t* kd = reinterpret_cast<device uint32_t*>(kh + size_t(d_slot) * size_t(hb));
  const device uint32_t* vs = reinterpret_cast<const device uint32_t*>(vh + size_t(s_slot) * size_t(hb));
  device uint32_t* vd = reinterpret_cast<device uint32_t*>(vh + size_t(d_slot) * size_t(hb));
  for (uint i = tid; i < hb_u32; i += 256u) { kd[i] = ks[i]; vd[i] = vs[i]; }
}

// Grid: {1, n_kv, 1}, TG: {256, 1, 1}. Copies ascending d = 0..keep-1 whenever commit_idx[d] != d.
kernel void univ_kv_path_commit(
    device uint8_t* k_cache [[buffer(0)]],
    device uint8_t* v_cache [[buffer(1)]],
    constant UnivKvPathCommitParams& p [[buffer(2)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tgp.y;
  if (h >= p.n_kv) return;
  const uint keep = metal::min(p.keep, 16u);
  const uint hb = univ_kv_head_bytes(p.head_dim, p.kv_mode), hb_u32 = hb >> 2u;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const size_t head_off = size_t(h) * size_t(p.kv_cap) * size_t(hb);
  device uint8_t* kh = k_cache + head_off;
  device uint8_t* vh = v_cache + head_off;
  for (uint d = 0u; d < keep; ++d) {
    const uint src = p.commit_idx[d];
    if (src != d) {
      univ_kv_copy_slot_u32(kh, vh, p.pos_base + src, p.pos_base + d,
                            p.kv_cap, p.is_sliding, pow2_slide, kv_mask, hb, hb_u32, tid);
    }
  }
}

// Grid: {1, n_kv, 1}, TG: {256, 1, 1}. Reads keep + commit_idx[16] from `ahead_state_buf` (UnivDfAheadState).
kernel void univ_kv_path_commit_indirect(
    device uint8_t* k_cache [[buffer(0)]],
    device uint8_t* v_cache [[buffer(1)]],
    const device UnivKvAheadState* ahead [[buffer(2)]],
    constant UnivKvPathCommitIndirectParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tgp.y;
  if (h >= p.n_kv) return;
  const uint keep = metal::min(ahead->keep, 16u);
  if (keep == 0u) return;
  const uint pos_base = (p.use_state_pos != 0u) ? (ahead->kv_pos - keep) : p.pos_base;
  const uint hb = univ_kv_head_bytes(p.head_dim, p.kv_mode), hb_u32 = hb >> 2u;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const size_t head_off = size_t(h) * size_t(p.kv_cap) * size_t(hb);
  device uint8_t* kh = k_cache + head_off;
  device uint8_t* vh = v_cache + head_off;
  for (uint d = 0u; d < keep; ++d) {
    const uint src = ahead->commit_idx[d];
    if (src != d) {
      univ_kv_copy_slot_u32(kh, vh, pos_base + src, pos_base + d,
                            p.kv_cap, p.is_sliding, pow2_slide, kv_mask, hb, hb_u32, tid);
    }
  }
}
)";
}

}  // namespace oxil::metal
