#include "kernels.hpp"
#include "kernels_moe_common.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Launch 1: Dense BF16 or affine {2,3,4,5,6,8}-bit router GEMV (1 SG/expert, 8 SG/TG) + parallel shared_gate GEMV!
// Eliminates shared_gate QMV from Launch 1b's 1-TG critical path and shares router_w/g_w for L=2.
const std::string kRouterGemvSrc = R"(
  const uint gy = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tok_base = threadgroup_position_in_grid.z * uint(SEQ_L);
  const uint lane = thread_index_in_simdgroup;
  if (gy == uint(NE / 8)) {
    if (sg == 0) {
      if constexpr (SEQ_L == 2) {
        float r0[1], r1[1];
        oxil_qmv_rows_l2<T, K, 1, 0, BITS_G, GS_G>(
            (const device uint8_t*)g_w, g_s, g_b, 0, (const device uint8_t*)g_w, g_s, g_b, 0,
            x + size_t(tok_base) * size_t(K), x + size_t(tok_base + 1u) * size_t(K), lane, r0, r1);
        if (lane == 0) {
          sh_gate_out[tok_base] = static_cast<T>(r0[0]);
          sh_gate_out[tok_base + 1u] = static_cast<T>(r1[0]);
        }
      } else {
        float r0[1];
        oxil_qmv_rows<T, K, 1, 0, BITS_G, GS_G>(
            (const device uint8_t*)g_w, g_s, g_b, 0, (const device uint8_t*)g_w, g_s, g_b, 0,
            x + size_t(tok_base) * size_t(K), lane, r0);
        if (lane == 0) sh_gate_out[tok_base] = static_cast<T>(r0[0]);
      }
    }
    return;
  }
  const uint expert = gy * 8 + sg;
  const device T* x0 = x + size_t(tok_base) * size_t(K);
  const device T* x1 = (SEQ_L == 2) ? (x + size_t(tok_base + 1u) * size_t(K)) : x0;
  if constexpr (BITS_RT == 0) {
    const device T* wr = router_w + size_t(expert) * size_t(K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = 0; i < K / 128; ++i) {
      const int bn = i * 128 + int(lane) * 4;
      const float w0 = float(wr[bn]), w1 = float(wr[bn + 1]), w2 = float(wr[bn + 2]), w3 = float(wr[bn + 3]);
      acc0 += w0 * float(x0[bn]) + w1 * float(x0[bn + 1]) + w2 * float(x0[bn + 2]) + w3 * float(x0[bn + 3]);
      if constexpr (SEQ_L == 2) {
        acc1 += w0 * float(x1[bn]) + w1 * float(x1[bn + 1]) + w2 * float(x1[bn + 2]) + w3 * float(x1[bn + 3]);
      }
    }
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      acc0 += simd_shuffle_down(acc0, sn);
      if constexpr (SEQ_L == 2) acc1 += simd_shuffle_down(acc1, sn);
    }
    if (lane == 0) {
      logits[size_t(tok_base) * size_t(NE) + size_t(expert)] = static_cast<T>(acc0);
      if constexpr (SEQ_L == 2) logits[size_t(tok_base + 1u) * size_t(NE) + size_t(expert)] = static_cast<T>(acc1);
    }
  } else {
    constexpr int RT_B = (BITS_RT == 0) ? 8 : BITS_RT;
    constexpr int RT_GS = (GS_RT == 0) ? 64 : GS_RT;
    if constexpr (SEQ_L == 2) {
      float r0[1], r1[1];
      oxil_qmv_rows_l2<T, K, 1, 0, RT_B, RT_GS>(
          (const device uint8_t*)router_w, router_s, router_b, size_t(expert),
          (const device uint8_t*)router_w, router_s, router_b, size_t(expert),
          x0, x1, lane, r0, r1);
      if (lane == 0) {
        logits[size_t(tok_base) * size_t(NE) + size_t(expert)] = static_cast<T>(r0[0]);
        logits[size_t(tok_base + 1u) * size_t(NE) + size_t(expert)] = static_cast<T>(r1[0]);
      }
    } else {
      float r0[1];
      oxil_qmv_rows<T, K, 1, 0, RT_B, RT_GS>(
          (const device uint8_t*)router_w, router_s, router_b, size_t(expert),
          (const device uint8_t*)router_w, router_s, router_b, size_t(expert),
          x0, lane, r0);
      if (lane == 0) logits[size_t(tok_base) * size_t(NE) + size_t(expert)] = static_cast<T>(r0[0]);
    }
  }
)";

// Launch 1b (32 threads/token): pure exact router softmax + top-K (zero QMV on critical path!).
const std::string kRouterTopkSrc = R"(
  const uint tok = threadgroup_position_in_grid.z;
  const uint lane = thread_index_in_simdgroup;
  threadgroup uint dummy[TOPK];
  oxil_router_topk_write<T, NE, TOPK>(
      logits + size_t(tok) * size_t(NE), lane,
      indices + size_t(tok) * size_t(TOPK), scores + size_t(tok) * size_t(TOPK), dummy);
)";

// Launch 2: Pure low-register shared + routed gate_up + SwiGLU (2 SG/TG matching Apple QMV sweet spot).
// SEQ_L=2 shares sh_w (Q8, low regs) across both tokens (-84 MB DRAM/step).
const std::string kMoeGateUpSrc = R"(
  const uint tok_base = threadgroup_position_in_grid.z * uint(SEQ_L);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  constexpr int RPS = 2, ROWS = 4;
  int b = int(threadgroup_position_in_grid.y);
  const size_t y_stride = size_t(TOPK * NI + NS);

  if (b < NS / ROWS) {
    const int out_row = b * ROWS + int(sg) * RPS;
    if constexpr (SEQ_L == 2) {
      float r0[2 * RPS], r1[2 * RPS];
      oxil_qmv_rows_l2<T, K, RPS, RPS, BITS_S, GS_S>(
          (const device uint8_t*)sh_w, sh_s, sh_b, size_t(out_row),
          (const device uint8_t*)sh_w, sh_s, sh_b, size_t(NS + out_row),
          x + size_t(tok_base) * size_t(K), x + size_t(tok_base + 1u) * size_t(K), lane, r0, r1);
      oxil_swiglu_store<T, RPS>(r0, y + size_t(tok_base) * y_stride + size_t(TOPK * NI + out_row), lane);
      oxil_swiglu_store<T, RPS>(r1, y + size_t(tok_base + 1u) * y_stride + size_t(TOPK * NI + out_row), lane);
    } else {
      float res[2 * RPS];
      oxil_qmv_rows<T, K, RPS, RPS, BITS_S, GS_S>(
          (const device uint8_t*)sh_w, sh_s, sh_b, size_t(out_row),
          (const device uint8_t*)sh_w, sh_s, sh_b, size_t(NS + out_row),
          x + size_t(tok_base) * size_t(K), lane, res);
      oxil_swiglu_store<T, RPS>(res, y + size_t(tok_base) * y_stride + size_t(TOPK * NI + out_row), lane);
    }
    return;
  }
  b -= NS / ROWS;
  const int slot_all = b / (NI / ROWS);
  const uint tok = tok_base + uint(slot_all / TOPK);
  const int slot = slot_all % TOPK;
  const int out_row = (b % (NI / ROWS)) * ROWS + int(sg) * RPS;
  const size_t expert = size_t(indices[size_t(tok) * size_t(TOPK) + size_t(slot)]);
  float res[2 * RPS];
  oxil_qmv_rows<T, K, RPS, RPS, BITS_R, GS_R>(
      (const device uint8_t*)r_w, r_s, r_b, expert * size_t(2 * NI) + size_t(out_row),
      (const device uint8_t*)r_w, r_s, r_b, expert * size_t(2 * NI) + size_t(NI + out_row),
      x + size_t(tok) * size_t(K), lane, res);
  oxil_swiglu_store<T, RPS>(res, y + size_t(tok) * y_stride + size_t(slot * NI + out_row), lane);
)";

// Launch 3: Routed down ([:1] view) + shared down.
// At SEQ_L == 2 (MTP verify): shares sd_w across BOTH tokens (-42 MB DRAM/step, exact 1:1
// 1024 B work balance with SH_SPLIT=1 -> 9 SGs/TG!) and deduplicates matching routed slots.
const std::string kMoeDownCombineSrc = R"(
  const uint tok_base = threadgroup_position_in_grid.z * uint(SEQ_L);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  constexpr int RPS = 2, NPART = TOPK + SH_SPLIT;
  const int out_row = int(threadgroup_position_in_grid.y) * RPS;
  const int slot = int(sg);
  const size_t y_stride = size_t(TOPK * NI + NS);
  const device T* y0 = y + size_t(tok_base) * y_stride;
  const device T* y1 = (SEQ_L == 2) ? (y + size_t(tok_base + 1u) * y_stride) : y0;
  const device uint32_t* idx0 = indices + size_t(tok_base) * size_t(TOPK);
  const device uint32_t* idx1 = (SEQ_L == 2) ? (indices + size_t(tok_base + 1u) * size_t(TOPK)) : idx0;
  threadgroup float part[SEQ_L * NPART * RPS];
  float res0[RPS], res1[RPS];

  if (slot >= TOPK) {
    if constexpr (SEQ_L == 2) {
      constexpr bool MATCH_L1_SPLIT = (BITS_S == 8 && NS >= 512 && (NS % 512) == 0);
      oxil_qmv_rows_l2<T, NS, RPS, 0, BITS_S, GS_S, MATCH_L1_SPLIT>(
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          y0 + size_t(TOPK * NI), y1 + size_t(TOPK * NI), lane, res0, res1);
    } else if constexpr (SH_SPLIT == 2) {
      const size_t k_off = size_t((slot - TOPK) * (NS / 2));
      oxil_qmv_rows_slice<T, NS, NS / 2, RPS, BITS_S, GS_S>(
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row), k_off,
          y0 + size_t(TOPK * NI) + k_off, lane, res0);
    } else {
      oxil_qmv_rows<T, NS, RPS, 0, BITS_S, GS_S>(
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          y0 + size_t(TOPK * NI), lane, res0);
    }
  } else {
    const size_t e0 = size_t(idx0[slot]);
    oxil_qmv_rows<T, NI, RPS, 0, BITS_R, GS_R>(
        (const device uint8_t*)rd_w, rd_s, rd_b, e0 * size_t(N) + size_t(out_row),
        (const device uint8_t*)rd_w, rd_s, rd_b, e0 * size_t(N) + size_t(out_row),
        y0 + size_t(slot * NI), lane, res0);
    if constexpr (SEQ_L == 2) {
      const size_t e1 = size_t(idx1[slot]);
      oxil_qmv_rows<T, NI, RPS, 0, BITS_R, GS_R>(
          (const device uint8_t*)rd_w, rd_s, rd_b, e1 * size_t(N) + size_t(out_row),
          (const device uint8_t*)rd_w, rd_s, rd_b, e1 * size_t(N) + size_t(out_row),
          y1 + size_t(slot * NI), lane, res1);
    }
  }
  if (lane == 0) {
    for (int r = 0; r < RPS; ++r) {
      part[slot * RPS + r] = res0[r];
      if constexpr (SEQ_L == 2) part[(NPART + slot) * RPS + r] = res1[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slot == 0 && int(lane) < RPS) {
    oxil_moe_combine_row<T, TOPK, RPS, SH_SPLIT>(
        part, scores + size_t(tok_base) * size_t(TOPK), sh_gate_in[tok_base],
        out + size_t(tok_base) * size_t(N), out_row, lane);
  }
  if constexpr (SEQ_L == 2) {
    if (slot == 1 && int(lane) < RPS) {
      oxil_moe_combine_row<T, TOPK, RPS, SH_SPLIT>(
          part + NPART * RPS, scores + size_t(tok_base + 1u) * size_t(TOPK),
          sh_gate_in[tok_base + 1u], out + size_t(tok_base + 1u) * size_t(N), out_row, lane);
    }
  }
)";

mx::array one_expert_view(const mx::array& stacked) {
  mx::Shape stop = stacked.shape();
  stop[0] = 1;
  return mx::slice(stacked, mx::Shape{0, 0, 0}, stop);
}

bool is_float_dtype(mx::Dtype dt) {
  return dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32;
}

void validate_affine_q(int bits, int gs, bool allow_dense, const char* label) {
  if (allow_dense && bits == 0) return;
  const bool ok_b = (bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8);
  const bool ok_g = (gs == 32 || gs == 64 || gs == 128);
  if (!ok_b || !ok_g) {
    throw std::invalid_argument(
        std::string("op_moe_decode_fused invalid affine spec for ") + label);
  }
}

void validate_quant_2d(
    const mx::array& w, const mx::array& s, const mx::array& b,
    int min_rows, bool exact_rows, int in_dim, int bits, int gs, mx::Dtype dt, const char* label) {
  const int w_cols = (in_dim * bits) / 32;
  const int g_cols = in_dim / gs;
  const bool rows_ok = exact_rows ? (w.shape(0) == min_rows) : (w.shape(0) >= min_rows);
  if (w.ndim() != 2 || s.ndim() != 2 || b.ndim() != 2 || !rows_ok ||
      s.shape(0) != w.shape(0) || b.shape(0) != w.shape(0) ||
      w.dtype() != mx::uint32 || s.dtype() != dt || b.dtype() != dt ||
      w.shape(1) != w_cols || s.shape(1) != g_cols || b.shape(1) != g_cols) {
    throw std::invalid_argument(
        std::string("op_moe_decode_fused invalid 2D quantized tensor for ") + label);
  }
}

void validate_quant_3d_stacked(
    const mx::array& w, const mx::array& s, const mx::array& b,
    int ne, int rows, int in_dim, int bits, int gs, mx::Dtype dt, const char* label) {
  const int w_cols = (in_dim * bits) / 32;
  const int g_cols = in_dim / gs;
  if (w.ndim() != 3 || s.ndim() != 3 || b.ndim() != 3 ||
      w.shape(0) != ne || s.shape(0) != ne || b.shape(0) != ne ||
      w.shape(1) != rows || s.shape(1) != rows || b.shape(1) != rows ||
      w.dtype() != mx::uint32 || s.dtype() != dt || b.dtype() != dt ||
      w.shape(2) != w_cols || s.shape(2) != g_cols || b.shape(2) != g_cols) {
    throw std::invalid_argument(
        std::string("op_moe_decode_fused invalid 3D stacked expert tensor for ") + label);
  }
  if (!w.is_available() || !s.is_available() || !b.is_available()) {
    mx::eval({w, s, b});
  }
  if (!w.flags().row_contiguous || !s.flags().row_contiguous || !b.flags().row_contiguous) {
    throw std::invalid_argument(
        std::string("op_moe_decode_fused non-contiguous 3D stacked expert tensor for ") + label);
  }
}

}  // namespace

std::unique_ptr<MlxArray> op_moe_decode_fused(
    const MlxArray& x, const MlxArray& router_w, const MlxArray& router_s, const MlxArray& router_b,
    const MlxArray& r_gu_w, const MlxArray& r_gu_s, const MlxArray& r_gu_b,
    const MlxArray& r_d_w, const MlxArray& r_d_s, const MlxArray& r_d_b,
    const MlxArray& sh_gu_w, const MlxArray& sh_gu_s, const MlxArray& sh_gu_b,
    const MlxArray& sh_d_w, const MlxArray& sh_d_s, const MlxArray& sh_d_b,
    const MlxArray& sh_g_w, const MlxArray& sh_g_s, const MlxArray& sh_g_b,
    rust::Slice<const std::int32_t> qspec) {
  if (qspec.size() < 13) {
    throw std::invalid_argument("op_moe_decode_fused expects 13 qspec entries");
  }
  static const auto k_router = mx::fast::metal_kernel(
      "oxil_moe_router_gate_gemv_v2",
      {"x", "router_w", "router_s", "router_b", "g_w", "g_s", "g_b"},
      {"logits", "sh_gate_out"}, kRouterGemvSrc, kMoeHeader);
  static const auto k_topk = mx::fast::metal_kernel(
      "oxil_moe_topk_only", {"logits"}, {"indices", "scores"}, kRouterTopkSrc, kMoeHeader);
  static const auto k_gate_up = mx::fast::metal_kernel(
      "oxil_moe_gate_up_swiglu_v2", {"x", "indices", "r_w", "r_s", "r_b", "sh_w", "sh_s", "sh_b"},
      {"y"}, kMoeGateUpSrc, kMoeHeader);
  static const auto k_down = mx::fast::metal_kernel(
      "oxil_moe_down_combine_v2",
      {"y", "indices", "scores", "sh_gate_in", "rd_w", "rd_s", "rd_b", "sd_w", "sd_s", "sd_b"},
      {"out"}, kMoeDownCombineSrc, kMoeHeader);

  const int tk = int(qspec[0]), bits_rt = int(qspec[1]), gs_rt = int(qspec[2]);
  const int bits_r_gu = int(qspec[3]), gs_r_gu = int(qspec[4]);
  const int bits_r_dn = int(qspec[5]), gs_r_dn = int(qspec[6]);
  const int bits_s_gu = int(qspec[7]), gs_s_gu = int(qspec[8]);
  const int bits_s_dn = int(qspec[9]), gs_s_dn = int(qspec[10]);
  const int bits_g = int(qspec[11]), gs_g = int(qspec[12]);
  validate_affine_q(bits_rt, gs_rt, true, "router");
  validate_affine_q(bits_r_gu, gs_r_gu, false, "routed_gate_up");
  validate_affine_q(bits_r_dn, gs_r_dn, false, "routed_down");
  validate_affine_q(bits_s_gu, gs_s_gu, false, "shared_gate_up");
  validate_affine_q(bits_s_dn, gs_s_dn, false, "shared_down");
  validate_affine_q(bits_g, gs_g, false, "shared_gate");

  mx::Dtype dt = x.inner.dtype();
  if (!is_float_dtype(dt) || x.inner.ndim() != 3 || x.inner.shape(0) != 1 ||
      router_w.inner.ndim() != 2 || r_gu_w.inner.ndim() != 3 || r_d_w.inner.ndim() != 3 ||
      sh_gu_w.inner.ndim() != 2 || sh_d_w.inner.ndim() != 2 || sh_g_w.inner.ndim() != 2) {
    throw std::invalid_argument("op_moe_decode_fused expects [1, L, K] float input and matching weight ranks");
  }
  int seq_len = x.inner.shape(1);
  int ne = router_w.inner.shape(0), k = x.inner.shape(2);
  if (r_gu_w.inner.shape(1) % 2 != 0 || sh_gu_w.inner.shape(0) % 2 != 0) {
    throw std::invalid_argument("op_moe_decode_fused gate_up rows must be even");
  }
  int ni = r_gu_w.inner.shape(1) / 2, ns = sh_gu_w.inner.shape(0) / 2, n = r_d_w.inner.shape(1);
  const int r_align = (bits_r_dn == 8) ? 256 : 512;
  const int s_align = (bits_s_dn == 8) ? 256 : 512;
  int seq_pair = (seq_len % 2 == 0) ? 2 : 1;
  int sh_split = (seq_pair == 1 && bits_s_dn == 8 && ns >= 512 && ns % 512 == 0) ? 2 : 1;
  if (seq_len <= 0 || tk <= 0 || tk > ne || tk + sh_split > 32 ||
      ne <= 0 || ne > 4096 || ne % 128 != 0 || k <= 0 || k % 512 != 0 ||
      ni <= 0 || ni % r_align != 0 || ns <= 0 || ns % s_align != 0 || n <= 0 || n % 2 != 0) {
    throw std::invalid_argument("op_moe_decode_fused unaligned or invalid tensor dimensions");
  }
  if (bits_rt == 0) {
    if (router_w.inner.dtype() != dt || router_w.inner.shape(1) != k) {
      throw std::invalid_argument("op_moe_decode_fused dense router dtype/shape mismatch");
    }
  } else {
    validate_quant_2d(
        router_w.inner, router_s.inner, router_b.inner, ne, true, k, bits_rt, gs_rt, dt, "router");
  }
  validate_quant_3d_stacked(
      r_gu_w.inner, r_gu_s.inner, r_gu_b.inner, ne, 2 * ni, k, bits_r_gu, gs_r_gu, dt, "routed_gate_up");
  validate_quant_3d_stacked(
      r_d_w.inner, r_d_s.inner, r_d_b.inner, ne, n, ni, bits_r_dn, gs_r_dn, dt, "routed_down");
  validate_quant_2d(
      sh_gu_w.inner, sh_gu_s.inner, sh_gu_b.inner, 2 * ns, true, k, bits_s_gu, gs_s_gu, dt, "shared_gate_up");
  validate_quant_2d(
      sh_d_w.inner, sh_d_s.inner, sh_d_b.inner, n, true, ns, bits_s_dn, gs_s_dn, dt, "shared_down");
  validate_quant_2d(
      sh_g_w.inner, sh_g_s.inner, sh_g_b.inner, 1, false, k, bits_g, gs_g, dt, "shared_gate");
  mx::array x_c = mx::contiguous(x.inner);

  int grid_z = seq_len / seq_pair;
  auto l1 = k_router(
      {x_c, router_w.inner, router_s.inner, router_b.inner, sh_g_w.inner, sh_g_s.inner, sh_g_b.inner},
      {mx::Shape{seq_len, ne}, mx::Shape{seq_len}}, {dt, dt},
      {32, ne + 8, grid_z}, {32, 8, 1},
      {{"T", dt}, {"K", k}, {"NE", ne}, {"SEQ_L", seq_pair},
       {"BITS_RT", bits_rt}, {"GS_RT", gs_rt}, {"BITS_G", bits_g}, {"GS_G", gs_g}},
      std::nullopt, false, {});

  auto l1b = k_topk(
      {l1.at(0)}, {mx::Shape{seq_len, tk}, mx::Shape{seq_len, tk}}, {mx::uint32, dt},
      {32, 1, seq_len}, {32, 1, 1},
      {{"T", dt}, {"NE", ne}, {"TOPK", tk}}, std::nullopt, false, {});

  int n_blocks_gu = ns / 4 + seq_pair * tk * (ni / 4);
  auto l2 = k_gate_up(
      {x_c, l1b.at(0), one_expert_view(r_gu_w.inner), one_expert_view(r_gu_s.inner),
       one_expert_view(r_gu_b.inner), sh_gu_w.inner, sh_gu_s.inner, sh_gu_b.inner},
      {mx::Shape{seq_len, tk * ni + ns}}, {dt},
      {32, n_blocks_gu * 2, grid_z}, {32, 2, 1},
      {{"T", dt}, {"K", k}, {"NI", ni}, {"NS", ns}, {"TOPK", tk}, {"SEQ_L", seq_pair},
       {"BITS_R", bits_r_gu}, {"GS_R", gs_r_gu}, {"BITS_S", bits_s_gu}, {"GS_S", gs_s_gu}},
      std::nullopt, false, {});

  int npart = tk + sh_split;
  auto l3 = k_down(
      {l2.at(0), l1b.at(0), l1b.at(1), l1.at(1), one_expert_view(r_d_w.inner),
       one_expert_view(r_d_s.inner), one_expert_view(r_d_b.inner),
       sh_d_w.inner, sh_d_s.inner, sh_d_b.inner},
      {mx::Shape{1, seq_len, n}}, {dt},
      {32, (n / 2) * npart, grid_z}, {32, npart, 1},
      {{"T", dt}, {"N", n}, {"NI", ni}, {"NS", ns}, {"TOPK", tk}, {"SEQ_L", seq_pair},
       {"SH_SPLIT", sh_split}, {"BITS_R", bits_r_dn}, {"GS_R", gs_r_dn},
       {"BITS_S", bits_s_dn}, {"GS_S", gs_s_dn}},
      std::nullopt, false, {});

  return std::make_unique<MlxArray>(std::move(l3.at(0)));
}

}  // namespace oxil::bridge
