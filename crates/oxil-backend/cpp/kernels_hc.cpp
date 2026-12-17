#include "kernels.hpp"
#include "kernels_pillar_c.hpp"
#include "kernels_qmv.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kHcFastHeader = kQmvHeader + R"(
template <typename T>
inline float4 oxil_tg_f4(const threadgroup T* p) {
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
)";

// Launch 1 (2-launch HC v6): Optional previous hc_inject write + per-stream RMSNorm into TG SRAM +
// coalesced affine {2,3,4,5,6,8}-bit split-K=4 down_proj (VPT=16, BLOCK=512 -> 4 K-iters for H=2048).
// Uses RPS=4 (36 TGs) for L=1 and RPS=2 (68 TGs) for L=2 to avoid register spills at SEQ_L=2.
const std::string kHcNormDownSrc = R"(
  const uint gy = threadgroup_position_in_grid.y;
  const uint tok_base = threadgroup_position_in_grid.z * uint(SEQ_L);
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint s = gy & 3;
  const uint g = gy >> 2;
  constexpr int HC = 4, K = HC * H, PER = H / 256, RPS = (SEQ_L == 2) ? 2 : 4;
  constexpr int ROWS_TG = 8 * RPS, NDG = R / ROWS_TG;
  constexpr int PR = HAS_INJ ? (R + HC) : R;
  threadgroup T xs[SEQ_L * H];
  threadgroup float npart[8];

  const size_t base = size_t(s) * size_t(H);
  const device T* wp = hc_norm + base;
  float wv[PER];
  for (int i = 0; i < PER; ++i) wv[i] = float(wp[int(t) + i * 256]);

  for (int tk = 0; tk < SEQ_L; ++tk) {
    const uint tok = tok_base + uint(tk);
    const device T* x_tok = x + size_t(tok) * size_t(K);
    float v[PER], ss = 0.0f;
    T y_mine = T(0.0f), n_mine = T(0.0f);
    if constexpr (HAS_WRITE == 1) {
      const device T* pb_tok = prev_branch + size_t(tok) * size_t(H);
      const float gs = float(prev_inj[size_t(tok) * size_t(HC) + size_t(s)]);
      for (int i = 0; i < PER; ++i) {
        const int k = int(t) + i * 256;
        const T y = T(float(x_tok[base + size_t(k)]) + float(T(float(pb_tok[k]) * gs)));
        if (i == int(g)) y_mine = y;
        v[i] = float(y);
        ss += v[i] * v[i];
      }
    } else {
      for (int i = 0; i < PER; ++i) {
        v[i] = float(x_tok[base + size_t(int(t) + i * 256)]);
        ss += v[i] * v[i];
      }
    }
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + eps);
    for (int i = 0; i < PER; ++i) {
      const int k = int(t) + i * 256;
      const T yn = T(v[i] * inv * (1.0f + wv[i]));
      xs[tk * H + k] = yn;
      if (i == int(g)) n_mine = yn;
    }
    if (int(g) < PER) {
      const size_t at = size_t(tok) * size_t(K) + base + size_t(g) * 256 + size_t(t);
      xn[at] = n_mine;
      if constexpr (EMIT_Y == 1) y_out[at] = y_mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr int VPT = 16, BLOCK = 512;
  constexpr uint SCALE_SHIFT = (GS_D == 128) ? 3u : ((GS_D == 64) ? 2u : 1u);
  constexpr size_t ROW_U16B = size_t(K / 16), ROW_GROUPS = size_t(K / GS_D);
  device float* pp0 = parts + (size_t(tok_base) * size_t(HC) + size_t(s)) * size_t(PR);
  device float* pp1 = (SEQ_L == 2)
      ? (parts + (size_t(tok_base + 1u) * size_t(HC) + size_t(s)) * size_t(PR)) : pp0;

  if (int(g) < NDG) {
    const size_t out_row = size_t(g) * size_t(ROWS_TG) + size_t(sg) * size_t(RPS);
    size_t w_idx = out_row * ROW_U16B + size_t(s) * size_t(H / 16) + size_t(lane);
    const device T* sp =
        down_s + out_row * ROW_GROUPS + size_t(s) * size_t(H / GS_D) + size_t(lane >> SCALE_SHIFT);
    const device T* bp =
        down_b + out_row * ROW_GROUPS + size_t(s) * size_t(H / GS_D) + size_t(lane >> SCALE_SHIFT);
    const threadgroup T* xp0 = xs + size_t(lane) * size_t(VPT);
    const threadgroup T* xp1 = xs + size_t(H) + size_t(lane) * size_t(VPT);
    float res0[RPS] = {0.0f}, res1[RPS] = {0.0f};
    for (int k = 0; k < H; k += BLOCK) {
      const float4 x0_0 = oxil_tg_f4(xp0), x0_1 = oxil_tg_f4(xp0 + 4);
      const float4 x0_2 = oxil_tg_f4(xp0 + 8), x0_3 = oxil_tg_f4(xp0 + 12);
      const float4 s0v = x0_0 + x0_1 + x0_2 + x0_3;
      const float s0 = s0v.x + s0v.y + s0v.z + s0v.w;
      float4 x1_0 = float4(0.0f), x1_1 = float4(0.0f), x1_2 = float4(0.0f), x1_3 = float4(0.0f);
      float s1 = 0.0f;
      if constexpr (SEQ_L == 2) {
        x1_0 = oxil_tg_f4(xp1); x1_1 = oxil_tg_f4(xp1 + 4);
        x1_2 = oxil_tg_f4(xp1 + 8); x1_3 = oxil_tg_f4(xp1 + 12);
        const float4 s1v = x1_0 + x1_1 + x1_2 + x1_3;
        s1 = s1v.x + s1v.y + s1v.z + s1v.w;
      }
      for (int r = 0; r < RPS; ++r) {
        float4 q0, q1, q2, q3;
        oxil_load_q16<BITS_D>((const device uint8_t*)down_w, w_idx + size_t(r) * ROW_U16B, q0, q1, q2, q3);
        const float sc = float(sp[size_t(r) * ROW_GROUPS]);
        const float bi = float(bp[size_t(r) * ROW_GROUPS]);
        res0[r] += sc * (dot(x0_0, q0) + dot(x0_1, q1) + dot(x0_2, q2) + dot(x0_3, q3)) + bi * s0;
        if constexpr (SEQ_L == 2) {
          res1[r] += sc * (dot(x1_0, q0) + dot(x1_1, q1) + dot(x1_2, q2) + dot(x1_3, q3)) + bi * s1;
        }
      }
      w_idx += 32; sp += size_t(BLOCK / GS_D); bp += size_t(BLOCK / GS_D);
      xp0 += size_t(BLOCK); xp1 += size_t(BLOCK);
    }
    for (int r = 0; r < RPS; ++r) {
      float v0 = simd_sum(res0[r]);
      if (lane == 0) pp0[out_row + size_t(r)] = v0;
      if constexpr (SEQ_L == 2) {
        float v1 = simd_sum(res1[r]);
        if (lane == 0) pp1[out_row + size_t(r)] = v1;
      }
    }
  } else if (HAS_INJ == 1 && int(sg) < HC) {
    const size_t out_row = size_t(R) + size_t(sg);
    size_t w_idx = out_row * ROW_U16B + size_t(s) * size_t(H / 16) + size_t(lane);
    const device T* sp =
        down_s + out_row * ROW_GROUPS + size_t(s) * size_t(H / GS_D) + size_t(lane >> SCALE_SHIFT);
    const device T* bp =
        down_b + out_row * ROW_GROUPS + size_t(s) * size_t(H / GS_D) + size_t(lane >> SCALE_SHIFT);
    const threadgroup T* xp0 = xs + size_t(lane) * size_t(VPT);
    const threadgroup T* xp1 = xs + size_t(H) + size_t(lane) * size_t(VPT);
    float res0 = 0.0f, res1 = 0.0f;
    for (int k = 0; k < H; k += BLOCK) {
      float4 q0, q1, q2, q3;
      oxil_load_q16<BITS_D>((const device uint8_t*)down_w, w_idx, q0, q1, q2, q3);
      const float sc = float(sp[0]), bi = float(bp[0]);
      const float4 x0_0 = oxil_tg_f4(xp0), x0_1 = oxil_tg_f4(xp0 + 4);
      const float4 x0_2 = oxil_tg_f4(xp0 + 8), x0_3 = oxil_tg_f4(xp0 + 12);
      const float4 s0v = x0_0 + x0_1 + x0_2 + x0_3;
      res0 += sc * (dot(x0_0, q0) + dot(x0_1, q1) + dot(x0_2, q2) + dot(x0_3, q3))
            + bi * (s0v.x + s0v.y + s0v.z + s0v.w);
      if constexpr (SEQ_L == 2) {
        const float4 x1_0 = oxil_tg_f4(xp1), x1_1 = oxil_tg_f4(xp1 + 4);
        const float4 x1_2 = oxil_tg_f4(xp1 + 8), x1_3 = oxil_tg_f4(xp1 + 12);
        const float4 s1v = x1_0 + x1_1 + x1_2 + x1_3;
        res1 += sc * (dot(x1_0, q0) + dot(x1_1, q1) + dot(x1_2, q2) + dot(x1_3, q3))
              + bi * (s1v.x + s1v.y + s1v.z + s1v.w);
      }
      w_idx += 32; sp += size_t(BLOCK / GS_D); bp += size_t(BLOCK / GS_D);
      xp0 += size_t(BLOCK); xp1 += size_t(BLOCK);
    }
    float v0 = simd_sum(res0);
    if (lane == 0) pp0[out_row] = v0;
    if constexpr (SEQ_L == 2) {
      float v1 = simd_sum(res1);
      if (lane == 0) pp1[out_row] = v1;
    }
  }
)";

// Launch 2 (2-launch HC v6, 256 TGs for H=2048, 64 threads/TG = 4 half-SIMDs/TG):
// Combines split-K parts into 1 KB acts SRAM -> 16-lane half-SIMD reads each full 256-weight row
// of up_w in one coalesced {2,3,4,5,6,8}-bit load, with hoisted float4 acts registers.
const std::string kHcUpMixSrc = R"(
  constexpr int HC = 4, VPT = 16, H_ITERS = 2;
  constexpr int PR = HAS_INJ ? (R + HC) : R;
  constexpr size_t ROW_U16B = size_t(R / 16), ROW_GROUPS = size_t(R / GS_U);
  constexpr uint SCALE_DIV = uint(GS_U / VPT);

  threadgroup T acts[SEQ_L * R];
  const uint gy = threadgroup_position_in_grid.y;
  const uint tok_base = threadgroup_position_in_grid.z * uint(SEQ_L);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint t = sg * 32u + lane;
  const float inv_hc = float(T(1.0f / float(HC)));
  const bool inj_thread = (HAS_INJ == 1) && (gy == 0) && (t < uint(HC));

  for (int tk = 0; tk < SEQ_L; ++tk) {
    const uint tok = tok_base + uint(tk);
    const device float* parts_tok = parts + size_t(tok) * size_t(HC * PR);
    for (int i = int(t); i < R; i += 64) {
      float raw = parts_tok[i] + parts_tok[PR + i] + parts_tok[2 * PR + i] + parts_tok[3 * PR + i];
      float v = float(T(raw * inv_hc));
      float sig = float(T(1.0f / (1.0f + metal::exp(-v))));
      acts[tk * R + i] = T(v * sig);
    }
    if (inj_thread) {
      const int i = R + int(t);
      float raw = parts_tok[i] + parts_tok[PR + i] + parts_tok[2 * PR + i] + parts_tok[3 * PR + i];
      float v = float(T(raw * inv_hc));
      float sig = float(T(1.0f / (1.0f + metal::exp(-v))));
      inj[size_t(tok) * size_t(HC) + size_t(t)] = T(2.0f * sig);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_id = lane >> 4;
  const uint hl = lane & 15u;
  const int h_base = int(gy) * 8 + int(sg) * 4 + int(half_id) * H_ITERS;

  const threadgroup T* a0p = acts + size_t(hl) * size_t(VPT);
  const float4 x0_0 = oxil_tg_f4(a0p), x0_1 = oxil_tg_f4(a0p + 4);
  const float4 x0_2 = oxil_tg_f4(a0p + 8), x0_3 = oxil_tg_f4(a0p + 12);
  const float4 s0v = x0_0 + x0_1 + x0_2 + x0_3;
  const float s0 = s0v.x + s0v.y + s0v.z + s0v.w;

  float4 x1_0 = float4(0.0f), x1_1 = float4(0.0f), x1_2 = float4(0.0f), x1_3 = float4(0.0f);
  float s1 = 0.0f;
  if constexpr (SEQ_L == 2) {
    const threadgroup T* a1p = acts + size_t(R) + size_t(hl) * size_t(VPT);
    x1_0 = oxil_tg_f4(a1p); x1_1 = oxil_tg_f4(a1p + 4);
    x1_2 = oxil_tg_f4(a1p + 8); x1_3 = oxil_tg_f4(a1p + 12);
    const float4 s1v = x1_0 + x1_1 + x1_2 + x1_3;
    s1 = s1v.x + s1v.y + s1v.z + s1v.w;
  }

  const size_t gq = size_t(hl / SCALE_DIV);
  const device T* xn0 = xn + size_t(tok_base) * size_t(HC * H);
  const device T* xn1 = (SEQ_L == 2) ? (xn + size_t(tok_base + 1u) * size_t(HC * H)) : xn0;
  float mix0[H_ITERS] = {0.0f, 0.0f}, mix1[H_ITERS] = {0.0f, 0.0f};

  for (int s = 0; s < HC; ++s) {
    const size_t row_s = size_t(s) * size_t(H) + size_t(h_base);
    for (int i = 0; i < H_ITERS; ++i) {
      const size_t nj = row_s + size_t(i);
      float4 q0, q1, q2, q3;
      oxil_load_q16<BITS_U>((const device uint8_t*)up_w, nj * ROW_U16B + size_t(hl), q0, q1, q2, q3);
      const float sc = float(up_s[nj * ROW_GROUPS + gq]);
      const float bi = float(up_b[nj * ROW_GROUPS + gq]);

      float d0 = sc * (dot(x0_0, q0) + dot(x0_1, q1) + dot(x0_2, q2) + dot(x0_3, q3)) + bi * s0;
      d0 += simd_shuffle_down(d0, 8);
      d0 += simd_shuffle_down(d0, 4);
      d0 += simd_shuffle_down(d0, 2);
      d0 += simd_shuffle_down(d0, 1);
      if (hl == 0) {
        const float gate0 = float(T(1.0f / (1.0f + metal::exp(-d0))));
        mix0[i] += float(T(gate0 * float(xn0[nj])));
      }
      if constexpr (SEQ_L == 2) {
        float d1 = sc * (dot(x1_0, q0) + dot(x1_1, q1) + dot(x1_2, q2) + dot(x1_3, q3)) + bi * s1;
        d1 += simd_shuffle_down(d1, 8);
        d1 += simd_shuffle_down(d1, 4);
        d1 += simd_shuffle_down(d1, 2);
        d1 += simd_shuffle_down(d1, 1);
        if (hl == 0) {
          const float gate1 = float(T(1.0f / (1.0f + metal::exp(-d1))));
          mix1[i] += float(T(gate1 * float(xn1[nj])));
        }
      }
    }
  }

  if (hl == 0) {
    device T* m0 = mixed + size_t(tok_base) * size_t(H) + size_t(h_base);
    for (int i = 0; i < H_ITERS; ++i) m0[i] = T(mix0[i] / float(HC));
    if constexpr (SEQ_L == 2) {
      device T* m1 = mixed + size_t(tok_base + 1u) * size_t(H) + size_t(h_base);
      for (int i = 0; i < H_ITERS; ++i) m1[i] = T(mix1[i] / float(HC));
    }
  }
)";

}  // namespace

std::unique_ptr<HcDecodeOut> op_hc_decode_fused(
    const MlxArray& hyper_in, const MlxArray& prev_branch, const MlxArray& prev_inj,
    bool has_write, bool emit_updated_hyper, const MlxArray& hc_norm,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& up_w, const MlxArray& up_s, const MlxArray& up_b,
    std::int32_t hidden_size, std::int32_t lowrank_dim, bool has_inject, float eps,
    rust::Slice<const std::int32_t> qspec) {
  if (qspec.size() < 4) throw std::invalid_argument("op_hc_decode_fused expects 4 qspec entries");
  static const auto k_norm_down = mx::fast::metal_kernel(
      "oxil_hc_norm_down_decode_v6",
      {"x", "prev_branch", "prev_inj", "hc_norm", "down_w", "down_s", "down_b", "eps"},
      {"parts", "xn", "y_out"}, kHcNormDownSrc, kHcFastHeader);
  static const auto k_up_mix = mx::fast::metal_kernel(
      "oxil_hc_up_mix_decode_v6",
      {"parts", "xn", "up_w", "up_s", "up_b"},
      {"mixed", "inj"}, kHcUpMixSrc, kHcFastHeader);

  const int bits_d = int(qspec[0]), gs_d = int(qspec[1]);
  const int bits_u = int(qspec[2]), gs_u = int(qspec[3]);
  auto valid_q = [](int b, int g) {
    return (b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8) &&
           (g == 32 || g == 64 || g == 128);
  };
  if (!valid_q(bits_d, gs_d) || !valid_q(bits_u, gs_u)) {
    throw std::invalid_argument("op_hc_decode_fused expects bits in {2,3,4,5,6,8} and gs in {32,64,128}");
  }
  mx::Dtype dt = hyper_in.inner.dtype();
  const bool dt_ok = (dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32);
  int h = int(hidden_size), r = int(lowrank_dim), hc = 4, k = hc * h;
  if (!dt_ok || hyper_in.inner.ndim() != 3 || hyper_in.inner.shape(0) != 1 ||
      hyper_in.inner.shape(2) != k) {
    throw std::invalid_argument("op_hc_decode_fused expects [1, L, 4*H] float hyper_in");
  }
  int seq_len = hyper_in.inner.shape(1);
  if (seq_len <= 0 || h <= 0 || h % 512 != 0 || h > 2048 || r != 256) {
    throw std::invalid_argument(
        "op_hc_decode_fused requires seq_len > 0, 512 <= H <= 2048 (H % 512 == 0), and R == 256");
  }
  int pr = has_inject ? (r + hc) : r;
  auto valid_q2d = [&](const mx::array& w, const mx::array& s, const mx::array& b,
                       int min_rows, bool exact_rows, int in_dim, int bits, int gs) {
    const bool rows_ok = exact_rows ? (w.shape(0) == min_rows) : (w.shape(0) >= min_rows);
    return w.ndim() == 2 && s.ndim() == 2 && b.ndim() == 2 && rows_ok &&
           s.shape(0) == w.shape(0) && b.shape(0) == w.shape(0) &&
           w.dtype() == mx::uint32 && s.dtype() == dt && b.dtype() == dt &&
           w.shape(1) == (in_dim * bits) / 32 &&
           s.shape(1) == in_dim / gs && b.shape(1) == in_dim / gs;
  };
  if (hc_norm.inner.dtype() != dt || hc_norm.inner.size() != size_t(k) ||
      !valid_q2d(down_w.inner, down_s.inner, down_b.inner, pr, false, k, bits_d, gs_d) ||
      !valid_q2d(up_w.inner, up_s.inner, up_b.inner, k, true, r, bits_u, gs_u)) {
    throw std::invalid_argument("op_hc_decode_fused weight/norm dtype or shape mismatch");
  }
  if (has_write && (prev_branch.inner.ndim() != 3 || prev_branch.inner.shape(0) != 1 ||
                    prev_branch.inner.shape(1) != seq_len || prev_branch.inner.shape(2) != h ||
                    prev_branch.inner.dtype() != dt ||
                    prev_inj.inner.ndim() != 3 || prev_inj.inner.shape(0) != 1 ||
                    prev_inj.inner.shape(1) != seq_len || prev_inj.inner.shape(2) != hc ||
                    prev_inj.inner.dtype() != dt)) {
    throw std::invalid_argument("op_hc_decode_fused prev_branch/prev_inj dtype or shape mismatch");
  }
  if (dt != mx::float32 && seq_len >= 3 && seq_len <= 8) {
    return op_hc_decode_fused_l8(
        hyper_in, prev_branch, prev_inj, has_write, emit_updated_hyper, hc_norm,
        down_w, down_s, down_b, up_w, up_s, up_b,
        hidden_size, lowrank_dim, has_inject, eps, qspec);
  }
  int seq_pair = (seq_len % 2 == 0) ? 2 : 1;
  int grid_z = seq_len / seq_pair;
  int total_g = (r / ((seq_pair == 2) ? 16 : 32)) + (has_inject ? 1 : 0);
  bool emit_y = has_write && emit_updated_hyper;

  mx::array eps_arr(eps, mx::float32);
  mx::array hyper_c = mx::contiguous(hyper_in.inner);
  mx::array pb_c = has_write ? mx::contiguous(prev_branch.inner) : prev_branch.inner;
  mx::array pi_c = has_write ? mx::contiguous(prev_inj.inner) : prev_inj.inner;
  mx::Shape y_shape = emit_y ? mx::Shape{1, seq_len, k} : mx::Shape{1};
  auto l1 = k_norm_down(
      {hyper_c, pb_c, pi_c, hc_norm.inner, down_w.inner, down_s.inner, down_b.inner, eps_arr},
      {mx::Shape{seq_len, hc, pr}, mx::Shape{1, seq_len, k}, y_shape},
      {mx::float32, dt, dt}, {256, total_g * hc, grid_z}, {256, 1, 1},
      {{"T", dt}, {"H", h}, {"R", r}, {"BITS_D", bits_d}, {"GS_D", gs_d},
       {"HAS_WRITE", has_write ? 1 : 0}, {"EMIT_Y", emit_y ? 1 : 0},
       {"HAS_INJ", has_inject ? 1 : 0}, {"SEQ_L", seq_pair}},
      std::nullopt, false, {});

  int inj_len = has_inject ? hc : 1;
  auto l2 = k_up_mix(
      {l1.at(0), l1.at(1), up_w.inner, up_s.inner, up_b.inner},
      {mx::Shape{1, seq_len, h}, mx::Shape{1, seq_len, inj_len}},
      {dt, dt}, {32, (h / 8) * 2, grid_z}, {32, 2, 1},
      {{"T", dt}, {"H", h}, {"R", r}, {"BITS_U", bits_u}, {"GS_U", gs_u},
       {"HAS_INJ", has_inject ? 1 : 0}, {"SEQ_L", seq_pair}},
      std::nullopt, false, {});

  auto out = std::make_unique<HcDecodeOut>();
  out->mixed_input = std::make_unique<MlxArray>(std::move(l2.at(0)));
  out->injection_weights = std::make_unique<MlxArray>(std::move(l2.at(1)));
  out->updated_hyper = std::make_unique<MlxArray>(emit_y ? std::move(l1.at(2)) : hyper_in.inner);
  return out;
}

std::unique_ptr<MlxArray> hc_decode_take_mixed(HcDecodeOut& out) { return std::move(out.mixed_input); }
std::unique_ptr<MlxArray> hc_decode_take_inj(HcDecodeOut& out) { return std::move(out.injection_weights); }
std::unique_ptr<MlxArray> hc_decode_take_hyper(HcDecodeOut& out) { return std::move(out.updated_hyper); }

}  // namespace oxil::bridge
