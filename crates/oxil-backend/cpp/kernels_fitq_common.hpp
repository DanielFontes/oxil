#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "mlx/mlx.h"

namespace oxil::bridge::fitq {

inline int code_tile_words(int code_id) {
  switch (code_id) {
    case 0: return 16;  // t2
    case 1: return 20;  // t2p5
    case 2: return 24;  // t3
    case 3: return 28;  // t3p5
    case 4: return 32;  // t4
    case 5: return 40;  // t5
    case 6: return 48;  // t6
    case 7: return 12;  // t1p5
    default: throw std::invalid_argument("invalid FITQ trellis code_id (expected 0..=7)");
  }
}

// Exact `packedrow` word count per row (`cols > 0 && cols % 32 == 0`, FITQ §5.6).
inline int packed_row_words(int cols, int code_id) {
  const int full = cols / 256;
  const int rem = cols % 256;
  const int tile_w = code_tile_words(code_id);
  int tail_w = 0;
  if (rem > 0) {
    const int n_steps = rem / 4;
    if (code_id <= 2 || code_id == 7) {
      const int step_bits = (code_id == 0) ? 8 : ((code_id == 1) ? 10 : ((code_id == 2) ? 12 : 6));
      tail_w = (n_steps * step_bits + 31) / 32;
    } else {
      const int coarse_bits = (code_id == 3) ? 6 : 8;
      const int fine_bits = (code_id <= 4) ? 2 : ((code_id == 5) ? 3 : 4);
      const int w_c = (n_steps * coarse_bits + 31) / 32;
      const int w_f = (n_steps * fine_bits) / 8;
      tail_w = w_c + w_f;
    }
  }
  return full * tile_w + tail_w;
}

// Validates mixed-code MoE expert metadata (`expert_codes [E] u8`, `word_offsets [E+1] i64`)
// so out-of-range code IDs or expert offsets can never trigger OOB GPU reads.
inline void validate_mixed_experts(
    const mlx::core::array& expert_codes,
    const mlx::core::array& word_offsets,
    int ne,
    size_t n_tile_rows,
    size_t k_tiles,
    size_t words_size,
    const char* fn_name) {
  if (expert_codes.dtype() != mlx::core::uint8 ||
      expert_codes.size() != static_cast<size_t>(ne) ||
      word_offsets.dtype() != mlx::core::int64 ||
      word_offsets.size() < static_cast<size_t>(ne)) {
    throw std::invalid_argument(std::string(fn_name) + ": invalid mixed expert buffer shapes/dtypes");
  }
  if (!expert_codes.is_available()) {
    mlx::core::eval(expert_codes);
  }
  if (!word_offsets.is_available()) {
    mlx::core::eval(word_offsets);
  }
  const uint8_t* codes_ptr = expert_codes.data<uint8_t>();
  const int64_t* off_ptr = word_offsets.data<int64_t>();
  const size_t tiles_per_exp = n_tile_rows * k_tiles;
  for (int e = 0; e < ne; ++e) {
    const int cid = static_cast<int>(codes_ptr[e]);
    const int w = code_tile_words(cid);  // rejects cid > 6
    const int64_t off = off_ptr[e];
    if (off < 0) {
      throw std::invalid_argument(std::string(fn_name) + ": negative mixed word_offset");
    }
    const size_t exp_words = tiles_per_exp * static_cast<size_t>(w);
    if (static_cast<size_t>(off) > words_size || exp_words > words_size - static_cast<size_t>(off)) {
      throw std::invalid_argument(std::string(fn_name) + ": mixed expert word slab out of bounds");
    }
  }
}

inline bool is_valid_rot_in(int r) {
  return r == 1 || r == 16 || r == 32 || r == 64 || r == 128 || r == 256 || r == 512 ||
         r == 1024 || r == 2048 || r == 4096;
}

inline bool is_valid_rot_out(int r) {
  return r == 1 || r == 16 || r == 32 || r == 64 || r == 128;
}

inline bool is_float_dtype(mlx::core::Dtype dt) {
  return dt == mlx::core::bfloat16 || dt == mlx::core::float16 || dt == mlx::core::float32;
}

// Returns a small view into a resident, row-contiguous stacked expert tensor (or 1D flat slab)
// so MLX's command-buffer byte tracker does not trigger 50 MB flushes per MoE layer.
// Always preserves `size >= 2` (and skips slicing for tensors <= 1 MB) so MLX binds the backing
// `MTLBuffer*` in `device` address space instead of inlining a 1-element `constant` value.
inline mlx::core::array one_expert_view_nd(const mlx::core::array& arr, const char* label) {
  if (!arr.is_available()) {
    mlx::core::eval(arr);
  }
  if (!arr.flags().row_contiguous) {
    throw std::invalid_argument(std::string(label) + ": non-contiguous stacked expert buffer");
  }
  if (arr.nbytes() <= (1u << 20u) || arr.ndim() == 0 || arr.shape(0) <= 1) {
    return arr;
  }
  mlx::core::Shape start(arr.ndim(), 0);
  mlx::core::Shape stop = arr.shape();
  if (arr.ndim() == 1) {
    stop[0] = std::min<int>(arr.shape(0), 4096);
  } else {
    stop[0] = 1;
  }
  return mlx::core::slice(arr, start, stop);
}

// Deterministic split-K factor `S(N, K)` independent of batch size `L` (guarantees 0-ULP L=8 == L=1).
inline int trellis_qmv_split_k(int n_rows, int k_cols) {
  const int n_tile_rows = n_rows / 16;
  const int k_col_groups = ((k_cols / 16) + 31) / 32;
  if (k_col_groups <= 1 || n_tile_rows >= 256) {
    return 1;
  }
  int target_s = 1;
  if (n_tile_rows < 32) {
    target_s = 8;
  } else if (n_tile_rows < 64) {
    target_s = 4;
  } else if (n_tile_rows < 128) {
    target_s = 4;
  } else {
    target_s = 2;
  }
  while (target_s > k_col_groups) {
    target_s >>= 1;
  }
  return target_s < 1 ? 1 : target_s;
}

// Internal C++ helper exposed from `kernels_fitq_rot_repack.cpp` so QMV/GEMM/MoE reuse one cached PSO.
std::pair<mlx::core::array, mlx::core::array> fitq_rotate_in_arrays(
    const mlx::core::array& x_2d,
    const mlx::core::array& isign,
    bool has_isign,
    int rot_in);

// Internal C++ helper exposed from `kernels_fitq_qmv.cpp` for deterministic split-K + output FWHT epilogue.
mlx::core::array fitq_epilogue_fwht_array(
    const mlx::core::array& partial_f32,
    const mlx::core::array& rscale,
    const mlx::core::array& osign,
    bool has_osign,
    int n_rows,
    int split_k,
    int rot_out,
    mlx::core::Dtype out_dtype);

// Internal C++ helper exposed from `kernels_fitq_moe_prefill.cpp` for per-expert input rotation.
std::pair<mlx::core::array, mlx::core::array> fitq_rotate_pairs_arrays(
    const mlx::core::array& src_2d,
    const mlx::core::array& pair_experts_u32,
    const mlx::core::array& isign_3d_view,
    bool has_isign,
    int rot_in,
    int top_k_div);

// Clean-room Metal shading language primitives implementing FITQ Specification v1.0 §6 & §7:
//   - Branchless shift-add `fitq_step_d<CODE>` matching FORMAT.md §6.2-§6.6 bit-for-bit
//   - Coalesced `uint4` tile-group word loader matching `fitq::code::repack_tile_words`
//   - Register-only `simd_shuffle_xor` Sylvester Walsh-Hadamard transforms (`rot <= 128`)
inline const std::string kFitqCommonHeader = R"(
using namespace metal;

constant uint32_t FITQ_SYAV_K[4] = {
  0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
constant uint32_t FITQ_STEP_K0[4] = {
  0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
constant uint32_t FITQ_STEP_K1[4] = {
  0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

template <int CODE>
inline constexpr int fitq_tile_words() {
  if constexpr (CODE == 0) return 16;
  else if constexpr (CODE == 1) return 20;
  else if constexpr (CODE == 2) return 24;
  else if constexpr (CODE == 3) return 28;
  else if constexpr (CODE == 4) return 32;
  else if constexpr (CODE == 5) return 40;
  else if constexpr (CODE == 6) return 48;
  else return 12;
}

template <int CODE>
inline constexpr float fitq_centre_f32() {
  if constexpr (CODE <= 2 || CODE == 7) return 126.35546875f;  // 32347 / 256 exact
  else if constexpr (CODE == 3) return 21.0f;
  else if constexpr (CODE == 4) return 28.5f;
  else if constexpr (CODE == 5) return 114.5f;
  else return 112.5f;
}

// Exact IEEE-754 half-representable center C0 so `half(q) - half(C0)` has 0-ULP error for all q in 0..255.
template <int CODE>
inline constexpr float fitq_c0_f32() {
  if constexpr (CODE <= 2 || CODE == 7) return 126.375f;
  else return fitq_centre_f32<CODE>();
}

// Residual `C0 - CENTRE` applied once in FP32 (`+0.01953125 * sum(x_rot)` for SyAv, 0 otherwise).
template <int CODE>
inline constexpr float fitq_delta_c_f32() {
  if constexpr (CODE <= 2 || CODE == 7) return 0.01953125f;
  else return 0.0f;
}

inline float fitq_centre_dyn(int code) {
  if (code <= 2 || code == 7) return 126.35546875f;
  if (code == 3) return 21.0f;
  if (code == 4) return 28.5f;
  if (code == 5) return 114.5f;
  return 112.5f;
}

inline float fitq_c0_dyn(int code) {
  return (code <= 2 || code == 7) ? 126.375f : fitq_centre_dyn(code);
}

inline float fitq_delta_c_dyn(int code) {
  return (code <= 2 || code == 7) ? 0.01953125f : 0.0f;
}

inline int fitq_tile_words_dyn(int code) {
  constexpr int tbl[8] = {16, 20, 24, 28, 32, 40, 48, 12};
  return tbl[code];
}

// Decoded per-quad-group words held in registers during the 16 steps of one 4-row quad group `g`.
struct FitqGroupWords {
  uint32_t c[7];
  uint32_t f[8];
};

// Loads the coarse + fine words for quad group `g` (0..3) of tile lane `tc` (0..gw-1)
// from a coalesced column-group base `grp_u4` (stride `gw` `uint4`s per quad-word plane).
template <int CODE>
inline void fitq_load_group_words(
    const device uint4* grp_u4, uint gw, uint tc, uint g, thread FitqGroupWords& w) {
  if constexpr (CODE == 7) {
    if (g == 0u) {
      const uint4 c0 = grp_u4[0u * size_t(gw) + size_t(tc)];
      const device uint32_t* c2p = (const device uint32_t*)(grp_u4 + 2u * size_t(gw) + size_t(tc));
      w.c[0] = c2p[3]; w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
    } else if (g == 1u) {
      const uint4 c0 = grp_u4[0u * size_t(gw) + size_t(tc)];
      const uint4 c1 = grp_u4[1u * size_t(gw) + size_t(tc)];
      w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
    } else if (g == 2u) {
      const uint4 c1 = grp_u4[1u * size_t(gw) + size_t(tc)];
      const uint4 c2 = grp_u4[2u * size_t(gw) + size_t(tc)];
      w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
    } else {
      const uint4 c2 = grp_u4[2u * size_t(gw) + size_t(tc)];
      w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
    }
    return;
  }
  const uint4 lead = grp_u4[size_t(g) * size_t(gw) + size_t(tc)];
  if constexpr (CODE == 0) {
    // t2 (W=16): qg 0..3 hold coarse[4g..+3]; prev = word 4*((g+3)&3)+3
    const uint prev_g = (g + 3u) & 3u;
    const device uint32_t* prev_p =
        (const device uint32_t*)(grp_u4 + size_t(prev_g) * size_t(gw) + size_t(tc));
    w.c[0] = prev_p[3];
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
  } else if constexpr (CODE == 1) {
    // t2p5 (W=20): qg 4 holds (w[4], w[9], w[14], w[19])
    const uint4 e4 = grp_u4[4u * size_t(gw) + size_t(tc)];
    const uint prev = (g == 0u) ? e4.w : ((g == 1u) ? e4.x : ((g == 2u) ? e4.y : e4.z));
    const uint cur5 = (g == 0u) ? e4.x : ((g == 1u) ? e4.y : ((g == 2u) ? e4.z : e4.w));
    w.c[0] = prev;
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w; w.c[5] = cur5;
  } else if constexpr (CODE == 2) {
    // t3 (W=24): qg 4 holds (w[4],w[5],w[10],w[11]), qg 5 holds (w[16],w[17],w[22],w[23])
    const uint4 e_cur = grp_u4[size_t(4u + (g >> 1u)) * size_t(gw) + size_t(tc)];
    const uint4 e_prv = grp_u4[size_t(4u + (((g + 3u) & 3u) >> 1u)) * size_t(gw) + size_t(tc)];
    w.c[0] = ((g & 1u) == 0u) ? e_prv.w : e_prv.y;
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
    w.c[5] = ((g & 1u) == 0u) ? e_cur.x : e_cur.z;
    w.c[6] = ((g & 1u) == 0u) ? e_cur.y : e_cur.w;
  } else if constexpr (CODE == 3) {
    // t3p5 (W=28): lead = fine[4g..+3]; qg 4..6 hold coarse[0..11]
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    if (g == 0u) {
      const uint4 c0 = grp_u4[4u * size_t(gw) + size_t(tc)];
      const device uint32_t* c2p =
          (const device uint32_t*)(grp_u4 + 6u * size_t(gw) + size_t(tc));
      w.c[0] = c2p[3]; w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
    } else if (g == 1u) {
      const uint4 c0 = grp_u4[4u * size_t(gw) + size_t(tc)];
      const uint4 c1 = grp_u4[5u * size_t(gw) + size_t(tc)];
      w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
    } else if (g == 2u) {
      const uint4 c1 = grp_u4[5u * size_t(gw) + size_t(tc)];
      const uint4 c2 = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
    } else {
      const uint4 c2 = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
    }
  } else if constexpr (CODE == 4) {
    // t4 (W=32): lead = fine[4g..+3]; qg 4+g = coarse[4g..+3]
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    const uint4 cg = grp_u4[size_t(4u + g) * size_t(gw) + size_t(tc)];
    const device uint32_t* pr_p =
        (const device uint32_t*)(grp_u4 + size_t(4u + ((g + 3u) & 3u)) * size_t(gw) + size_t(tc));
    w.c[0] = pr_p[3]; w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
  } else if constexpr (CODE == 5) {
    // t5 (W=40): lead = fine[6g..+3]; qg 4..9 pack (f4,f5, c0..c3) per group
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    if (g == 0u) {
      const uint4 a = grp_u4[4u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[5u * size_t(gw) + size_t(tc)];
      const device uint32_t* p9 =
          (const device uint32_t*)(grp_u4 + 9u * size_t(gw) + size_t(tc));
      w.f[4] = a.x; w.f[5] = a.y;
      w.c[0] = p9[3]; w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
    } else if (g == 1u) {
      const uint4 a = grp_u4[5u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.f[4] = a.z; w.f[5] = a.w;
      w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
    } else if (g == 2u) {
      const uint4 a = grp_u4[7u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[8u * size_t(gw) + size_t(tc)];
      const device uint32_t* p6 =
          (const device uint32_t*)(grp_u4 + 6u * size_t(gw) + size_t(tc));
      w.f[4] = a.x; w.f[5] = a.y;
      w.c[0] = p6[3]; w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
    } else {
      const uint4 a = grp_u4[8u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[9u * size_t(gw) + size_t(tc)];
      w.f[4] = a.z; w.f[5] = a.w;
      w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
    }
  } else {
    // t6 (W=48): lead = fine[8g..+3]; qg 4+2g = fine[8g+4..+7]; qg 5+2g = coarse[4g..+3]
    const uint4 fhi = grp_u4[size_t(4u + 2u * g) * size_t(gw) + size_t(tc)];
    const uint4 cg = grp_u4[size_t(5u + 2u * g) * size_t(gw) + size_t(tc)];
    const device uint32_t* pr_p =
        (const device uint32_t*)(grp_u4 + size_t(5u + 2u * ((g + 3u) & 3u)) * size_t(gw) + size_t(tc));
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    w.f[4] = fhi.x; w.f[5] = fhi.y; w.f[6] = fhi.z; w.f[7] = fhi.w;
    w.c[0] = pr_p[3]; w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
  }
}

// Decodes packed 4-byte step `s` (0..15) of a quad group into 4 uint8 codes (FITQ §6.2-§6.6).
template <int CODE>
inline uint32_t fitq_step_d(thread const FitqGroupWords& w, uint s) {
  const uint p = s & 3u;
  if constexpr (CODE == 0) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 1) {
    const uint bit = 10u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 2) {
    const uint bit = 12u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 3) {
    const uint bit = 8u + 6u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh <= 8u)
        ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
        : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
    return cv + (fv << 2u);
  } else if constexpr (CODE == 4) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
    return cv + (fv << 2u);
  } else if constexpr (CODE == 5) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint fb = (s < 8u) ? 0u : 3u;
    const uint32_t u0 = w.f[fb], u1 = w.f[fb + 1u], u2 = w.f[fb + 2u];
    const uint m = s & 7u;
    uint32_t fv;
    if (m == 0u) fv = u0 & 0x07070707u;
    else if (m == 1u) fv = (u0 >> 3u) & 0x07070707u;
    else if (m == 2u) fv = u1 & 0x07070707u;
    else if (m == 3u) fv = (u1 >> 3u) & 0x07070707u;
    else if (m == 4u) fv = u2 & 0x07070707u;
    else if (m == 5u) fv = (u2 >> 3u) & 0x07070707u;
    else if (m == 6u) fv = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    else fv = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    return (cv << 2u) + ((fv << 3u) - fv);
  } else if constexpr (CODE == 7) {
    const uint bit = 8u + 6u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh <= 8u)
        ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
        : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 1u] >> (4u * (s & 1u))) & 0x0F0F0F0Fu;
    return (cv << 2u) + fv + (fv << 1u);
  }
}

// Dynamic dispatch wrappers for heterogeneous per-expert `.fitq` MoE projections.
inline void fitq_load_group_words_dyn(
    int code, const device uint4* grp_u4, uint gw, uint tc, uint g, thread FitqGroupWords& w) {
  switch (code) {
    case 0: fitq_load_group_words<0>(grp_u4, gw, tc, g, w); break;
    case 1: fitq_load_group_words<1>(grp_u4, gw, tc, g, w); break;
    case 2: fitq_load_group_words<2>(grp_u4, gw, tc, g, w); break;
    case 3: fitq_load_group_words<3>(grp_u4, gw, tc, g, w); break;
    case 4: fitq_load_group_words<4>(grp_u4, gw, tc, g, w); break;
    case 5: fitq_load_group_words<5>(grp_u4, gw, tc, g, w); break;
    case 6: fitq_load_group_words<6>(grp_u4, gw, tc, g, w); break;
    default: fitq_load_group_words<7>(grp_u4, gw, tc, g, w); break;
  }
}

inline uint32_t fitq_step_d_dyn(int code, thread const FitqGroupWords& w, uint s) {
  switch (code) {
    case 0: return fitq_step_d<0>(w, s);
    case 1: return fitq_step_d<1>(w, s);
    case 2: return fitq_step_d<2>(w, s);
    case 3: return fitq_step_d<3>(w, s);
    case 4: return fitq_step_d<4>(w, s);
    case 5: return fitq_step_d<5>(w, s);
    case 6: return fitq_step_d<6>(w, s);
    default: return fitq_step_d<7>(w, s);
  }
}

// Normalized in-register Sylvester FWHT for ROT in {1, 16, 32, 64, 128} where lane `lane` (0..31)
// holds 4 contiguous values `[4*lane + 0..3]`. Zero SRAM, zero barriers.
template <int ROT, bool NORMALIZE = true>
inline void fitq_fwht_simd_v4(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
  if constexpr (ROT == 1) {
    return;
  } else {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    constexpr ushort MAX_S = (ROT == 16) ? 2u : ((ROT == 32) ? 4u : ((ROT == 64) ? 8u : 16u));
    for (ushort s = 1u; s <= MAX_S; s <<= 1u) {
      const float p0 = simd_shuffle_xor(v0, s);
      const float p1 = simd_shuffle_xor(v1, s);
      const float p2 = simd_shuffle_xor(v2, s);
      const float p3 = simd_shuffle_xor(v3, s);
      const bool hi = (lane & uint(s)) != 0u;
      v0 = hi ? (p0 - v0) : (v0 + p0);
      v1 = hi ? (p1 - v1) : (v1 + p1);
      v2 = hi ? (p2 - v2) : (v2 + p2);
      v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    if constexpr (NORMALIZE) {
      constexpr float SC = (ROT == 16) ? 0.25f :
                           ((ROT == 32) ? 0.17677669529663688f :
                           ((ROT == 64) ? 0.125f : 0.08838834764831844f));
      v0 *= SC; v1 *= SC; v2 *= SC; v3 *= SC;
    }
  }
}

// Runtime-ROT variant of `fitq_fwht_simd_v4` (avoids PSO explosion across rot_out values).
inline void fitq_fwht_simd_v4_dyn(
    int rot, thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
  if (rot == 1) return;
  if (rot == 16) { fitq_fwht_simd_v4<16, true>(v0, v1, v2, v3, lane); return; }
  if (rot == 32) { fitq_fwht_simd_v4<32, true>(v0, v1, v2, v3, lane); return; }
  if (rot == 64) { fitq_fwht_simd_v4<64, true>(v0, v1, v2, v3, lane); return; }
  fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
}

// Unnormalized in-register Sylvester FWHT for `G` in {2, 4, 8, 16, 32} (1 value per lane).
inline float fitq_fwht_simd_g(float v, uint g_size, uint lane) {
  for (ushort s = 1u; uint(s) < g_size; s <<= 1u) {
    const float p = simd_shuffle_xor(v, s);
    v = ((lane & uint(s)) != 0u) ? (p - v) : (v + p);
  }
  return v;
}

// Applies 4 consecutive LSB-first sign bits starting at `bit_base` (must satisfy `bit_base % 4 == 0`).
// Templated on pointer type so both `device` and MLX scalar `constant` address spaces bind cleanly.
template <typename SignPtr>
inline void fitq_apply_sign4(
    SignPtr signs, size_t bit_base,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
  const uint32_t w = signs[bit_base >> 5u];
  const uint sh = uint(bit_base & 31u);
  const uint nib = (w >> sh) & 0xFu;
  if (nib & 1u) v0 = -v0;
  if (nib & 2u) v1 = -v1;
  if (nib & 4u) v2 = -v2;
  if (nib & 8u) v3 = -v3;
}

template <typename U>
inline U fitq_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// Address-space-polymorphic 4-element loaders so 1-element MLX `constant` bindings compile cleanly
// while `device` tensors keep coalesced 32-bit / 64-bit vector loads.
inline float4 fitq_load_u8_centered_f4(const device uint8_t* p, uint c4) {
  return float4(as_type<uchar4>(((const device uint32_t*)p)[c4])) - float4(128.0f);
}
inline float4 fitq_load_u8_centered_f4(const constant uint8_t* p, uint c4) {
  const uint c = c4 * 4u;
  return float4(float(p[c]), float(p[c + 1u]), float(p[c + 2u]), float(p[c + 3u])) - float4(128.0f);
}
inline half4 fitq_load_u8_centered_h4(const device uint8_t* p, uint c4) {
  return half4(as_type<uchar4>(((const device uint32_t*)p)[c4])) - half4(128.0h);
}
inline half4 fitq_load_u8_centered_h4(const constant uint8_t* p, uint c4) {
  const uint c = c4 * 4u;
  return half4(half(p[c]), half(p[c + 1u]), half(p[c + 2u]), half(p[c + 3u])) - half4(128.0h);
}
inline float4 fitq_load_half4_f4(const device half* p, size_t off_v4) {
  return float4(((const device half4*)p)[off_v4]);
}
inline float4 fitq_load_half4_f4(const constant half* p, size_t off_v4) {
  const size_t c = off_v4 * 4u;
  return float4(float(p[c]), float(p[c + 1u]), float(p[c + 2u]), float(p[c + 3u]));
}
)";

}  // namespace oxil::bridge::fitq
