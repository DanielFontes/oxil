#include "kernels_pillar_c.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Fused 1-launch Metal GDN L=2 verification recurrence emitting `(output, state_after_1, state_after_2)`.
// Grid: 8 row-tiles/head x HV heads = 256 TGs (128 threads = 4 SGs/TG, 4 rows/SG, float4 coalesced).
const std::string kGdnVerifyL2Src = R"(
  const uint tile = threadgroup_position_in_grid.x;
  const uint hv = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  constexpr int ROWS_SG = 4;
  constexpr int DK4 = D / 4;
  const uint dv_base = tile * 16u + sg * uint(ROWS_SG);
  const uint kh = hv / uint(HV / HK);

  const size_t qk0 = size_t(kh) * size_t(D) + size_t(lane) * 4u;
  const size_t qk1 = (size_t(HK) + size_t(kh)) * size_t(D) + size_t(lane) * 4u;
  const float4 q0 = float4(float(q[qk0]), float(q[qk0 + 1]), float(q[qk0 + 2]), float(q[qk0 + 3]));
  const float4 k0 = float4(float(k[qk0]), float(k[qk0 + 1]), float(k[qk0 + 2]), float(k[qk0 + 3]));
  const float4 q1 = float4(float(q[qk1]), float(q[qk1 + 1]), float(q[qk1 + 2]), float(q[qk1 + 3]));
  const float4 k1 = float4(float(k[qk1]), float(k[qk1 + 1]), float(k[qk1 + 2]), float(k[qk1 + 3]));

  const float g0 = g[hv];
  const float g1 = g[size_t(HV) + size_t(hv)];
  const float b0 = float(beta[hv]);
  const float b1 = float(beta[size_t(HV) + size_t(hv)]);

  const size_t s_head = size_t(hv) * size_t(D) * size_t(DK4);
  const device float4* st_in4 = (const device float4*)state_in + s_head;
  device float4* st1_4 = (device float4*)state1_out + s_head;
  device float4* st2_4 = (device float4*)state2_out + s_head;

  const size_t v0_base = size_t(hv) * size_t(D);
  const size_t v1_base = (size_t(HV) + size_t(hv)) * size_t(D);

  float4 sr[ROWS_SG];
  float vv0[ROWS_SG], vv1[ROWS_SG];
  for (uint r = 0u; r < uint(ROWS_SG); ++r) {
    const uint dv = dv_base + r;
    const size_t row_off = size_t(dv) * size_t(DK4) + size_t(lane);
    sr[r] = (HAS_STATE == 1) ? st_in4[row_off] : float4(0.0f);
    vv0[r] = float(v[v0_base + size_t(dv)]);
    vv1[r] = float(v[v1_base + size_t(dv)]);
  }
  for (uint r = 0u; r < uint(ROWS_SG); ++r) {
    const uint dv = dv_base + r;
    const size_t row_off = size_t(dv) * size_t(DK4) + size_t(lane);
    float4 s = sr[r] * g0;
    const float kv0 = simd_sum(metal::dot(s, k0));
    s += ((vv0[r] - kv0) * b0) * k0;
    st1_4[row_off] = s;
    const float o0 = simd_sum(metal::dot(s, q0));
    if (lane == 0u) out[v0_base + size_t(dv)] = T(o0);

    s *= g1;
    const float kv1 = simd_sum(metal::dot(s, k1));
    s += ((vv1[r] - kv1) * b1) * k1;
    st2_4[row_off] = s;
    const float o1 = simd_sum(metal::dot(s, q1));
    if (lane == 0u) out[v1_base + size_t(dv)] = T(o1);
  }
)";

// Milestone 7 + v0.1.8: Register-resident single-pass Metal GDN recurrence for 1 <= steps <= 8.
// Runtime `steps_in` compiles ONE PSO for all keep values, staging q/k/v/g/b in TG SRAM with
// parallel SG loads and `STATE_ONLY == 1` rollback skipping output dot-products & global writes.
const std::string kGdnVerifyMultiSrc = R"(
  const uint tile = threadgroup_position_in_grid.x;
  const uint hv = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  constexpr int ROWS_SG = 4;
  constexpr int DK4 = D / 4;
  const int steps = tree_params[0];
  const int trunk_len = tree_params[1];
  const int fork_idx = tree_params[2];
  const bool has_fork = (trunk_len < steps);
  const uint dv_base = tile * 16u + sg * uint(ROWS_SG);
  const uint kh = hv / uint(HV / HK);

  threadgroup float4 tg_q[8 * 32];
  threadgroup float4 tg_k[8 * 32];
  threadgroup float tg_v[8 * 16];
  threadgroup float tg_g[8];
  threadgroup float tg_b[8];

  if (STATE_ONLY == 0 && sg == 0u) {
    for (int t = 0; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(HK) + size_t(kh)) * size_t(D) + size_t(lane) * 4u;
      tg_q[t * 32 + int(lane)] = float4(
          float(q[qk]), float(q[qk + 1]), float(q[qk + 2]), float(q[qk + 3]));
    }
  } else if (sg == 1u) {
    for (int t = 0; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(HK) + size_t(kh)) * size_t(D) + size_t(lane) * 4u;
      tg_k[t * 32 + int(lane)] = float4(
          float(k[qk]), float(k[qk + 1]), float(k[qk + 2]), float(k[qk + 3]));
    }
  } else if (sg == 2u && int(lane) < steps) {
    const size_t gb = size_t(lane) * size_t(HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = float(beta[gb]);
  }
  if (int(tid) < steps * 16) {
    const uint vt_idx = tid >> 4u;
    const uint dv_loc = tid & 15u;
    const size_t v_off =
        (size_t(vt_idx) * size_t(HV) + size_t(hv)) * size_t(D) + size_t(tile * 16u + dv_loc);
    tg_v[tid] = float(v[v_off]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t s_head = size_t(hv) * size_t(D) * size_t(DK4);
  const device float4* st_in4 = (const device float4*)state_in + s_head;
  device float4* st_out4 = (device float4*)state_out + s_head;

  for (uint r = 0u; r < uint(ROWS_SG); ++r) {
    const uint dv = dv_base + r;
    const uint dv_loc = sg * uint(ROWS_SG) + r;
    const size_t row_off = size_t(dv) * size_t(DK4) + size_t(lane);
    float4 s = (HAS_STATE == 1) ? st_in4[row_off] : float4(0.0f);
    float4 s_fork = float4(0.0f);
    float4 s_trunk_end = float4(0.0f);
    for (int t = 0; t < steps; ++t) {
      if (has_fork && t == trunk_len) {
        s_trunk_end = s;
        s = s_fork;
      }
      const float4 kt = tg_k[t * 32 + int(lane)];
      s *= tg_g[t];
      const float kv = simd_sum(metal::dot(s, kt));
      const float vt = tg_v[t * 16 + int(dv_loc)];
      s += ((vt - kv) * tg_b[t]) * kt;
      if (STATE_ONLY == 0) {
        const float4 qt = tg_q[t * 32 + int(lane)];
        const float ot = simd_sum(metal::dot(s, qt));
        if (lane == 0u) {
          const size_t v_off = (size_t(t) * size_t(HV) + size_t(hv)) * size_t(D) + size_t(dv);
          out[v_off] = T(ot);
        }
      }
      if (has_fork && t == fork_idx) {
        s_fork = s;
      }
    }
    st_out4[row_off] = has_fork ? s_trunk_end : s;
  }
)";

}  // namespace

std::unique_ptr<GdnVerifyL2Out> op_gdn_verify_l2_with_s1(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_gdn_verify_l2_with_s1",
      {"q", "k", "v", "g", "beta", "state_in"},
      {"out", "state1_out", "state2_out"},
      kGdnVerifyL2Src);

  int hk = q.inner.shape(2);
  int d = q.inner.shape(3);
  int hv = v.inner.shape(2);
  if (q.inner.shape(0) != 1 || q.inner.shape(1) != 2 || d != 128 || hv % hk != 0) {
    throw std::invalid_argument("op_gdn_verify_l2_with_s1 requires B=1, L=2, D=128, HV%HK==0");
  }
  mx::Dtype dt = q.inner.dtype();
  mx::array st_in = has_state ? mx::contiguous(mx::astype(initial_state.inner, mx::float32))
                              : mx::zeros({1}, mx::float32);
  mx::array qc = mx::contiguous(q.inner);
  mx::array kc = mx::contiguous(k.inner);
  mx::array vc = mx::contiguous(v.inner);
  mx::array gc = mx::contiguous(mx::astype(g.inner, mx::float32));
  mx::array bc = mx::contiguous(beta.inner);
  mx::Shape st_shape{1, hv, d, d};
  auto outs = kernel(
      {qc, kc, vc, gc, bc, st_in},
      {mx::Shape{1, 2, hv, d}, st_shape, st_shape},
      {dt, mx::float32, mx::float32},
      {128 * 8, hv, 1},
      {128, 1, 1},
      {{"T", dt}, {"HK", hk}, {"HV", hv}, {"D", d}, {"HAS_STATE", has_state ? 1 : 0}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<GdnVerifyL2Out>();
  out->output = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->state_after_1 = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->state_after_2 = std::make_unique<MlxArray>(std::move(outs.at(2)));
  return out;
}

std::unique_ptr<MlxArrayPair> op_gdn_verify_multi_tree(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps,
    std::int32_t trunk_len,
    std::int32_t fork_idx) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_gdn_verify_multi",
      {"q", "k", "v", "g", "beta", "state_in", "tree_params"},
      {"out", "state_out"},
      kGdnVerifyMultiSrc);

  if (q.inner.ndim() != 4 || k.inner.ndim() != 4 || v.inner.ndim() != 4) {
    throw std::invalid_argument("op_gdn_verify_multi_tree requires 4D q/k/v");
  }
  int seq_len = q.inner.shape(1);
  int hk = q.inner.shape(2);
  int d = q.inner.shape(3);
  int hv = v.inner.shape(2);
  int st = static_cast<int>(steps);
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (q.inner.shape(0) != 1 || st < 1 || st > 8 || st > seq_len || d != 128 ||
      hk <= 0 || hv <= 0 || hv % hk != 0 || tl < 1 || tl > st || fi < 0 || fi >= tl) {
    throw std::invalid_argument("op_gdn_verify_multi_tree invalid shape or tree parameters");
  }
  mx::Dtype dt = q.inner.dtype();
  mx::array st_in = has_state ? mx::contiguous(mx::astype(initial_state.inner, mx::float32))
                              : mx::zeros({1}, mx::float32);
  mx::array qc = mx::contiguous(q.inner);
  mx::array kc = mx::contiguous(k.inner);
  mx::array vc = mx::contiguous(v.inner);
  mx::array gc = mx::contiguous(mx::astype(g.inner, mx::float32));
  mx::array bc = mx::contiguous(beta.inner);
  std::int32_t tp_vals[3] = {steps, trunk_len, fork_idx};
  mx::array tp_arr(tp_vals, mx::Shape{3}, mx::int32);
  auto outs = kernel(
      {qc, kc, vc, gc, bc, st_in, tp_arr},
      {mx::Shape{1, st, hv, d}, mx::Shape{1, hv, d, d}},
      {dt, mx::float32},
      {128 * 8, hv, 1},
      {128, 1, 1},
      {{"T", dt},
       {"HK", hk},
       {"HV", hv},
       {"D", d},
       {"HAS_STATE", has_state ? 1 : 0},
       {"STATE_ONLY", 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArrayPair>(MlxArrayPair{
      std::make_unique<MlxArray>(std::move(outs.at(0))),
      std::make_unique<MlxArray>(std::move(outs.at(1))),
  });
}

std::unique_ptr<MlxArrayPair> op_gdn_verify_multi(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps) {
  return op_gdn_verify_multi_tree(q, k, v, g, beta, initial_state, has_state, steps, steps, 0);
}

std::unique_ptr<MlxArray> op_gdn_verify_rollback(
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_gdn_verify_multi",
      {"q", "k", "v", "g", "beta", "state_in", "tree_params"},
      {"out", "state_out"},
      kGdnVerifyMultiSrc);

  if (k.inner.ndim() != 4 || v.inner.ndim() != 4) {
    throw std::invalid_argument("op_gdn_verify_rollback requires 4D k/v");
  }
  int seq_len = k.inner.shape(1);
  int hk = k.inner.shape(2);
  int d = k.inner.shape(3);
  int hv = v.inner.shape(2);
  int st = static_cast<int>(steps);
  if (k.inner.shape(0) != 1 || st < 1 || st > 8 || st > seq_len || d != 128 ||
      hk <= 0 || hv <= 0 || hv % hk != 0) {
    throw std::invalid_argument("op_gdn_verify_rollback requires B=1, 1<=steps<=min(8,L), D=128");
  }
  mx::Dtype dt = k.inner.dtype();
  mx::array st_in = has_state ? mx::contiguous(mx::astype(initial_state.inner, mx::float32))
                              : mx::zeros({1}, mx::float32);
  mx::array kc = mx::contiguous(k.inner);
  mx::array vc = mx::contiguous(v.inner);
  mx::array gc = mx::contiguous(mx::astype(g.inner, mx::float32));
  mx::array bc = mx::contiguous(beta.inner);
  std::int32_t tp_vals[3] = {steps, steps, 0};
  mx::array tp_arr(tp_vals, mx::Shape{3}, mx::int32);
  auto outs = kernel(
      {kc, kc, vc, gc, bc, st_in, tp_arr},
      {mx::Shape{1}, mx::Shape{1, hv, d, d}},
      {dt, mx::float32},
      {128 * 8, hv, 1},
      {128, 1, 1},
      {{"T", dt},
       {"HK", hk},
       {"HV", hv},
       {"D", d},
       {"HAS_STATE", has_state ? 1 : 0},
       {"STATE_ONLY", 1}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(1)));
}

std::unique_ptr<MlxArray> gdn_l2_take_output(GdnVerifyL2Out& out) { return std::move(out.output); }
std::unique_ptr<MlxArray> gdn_l2_take_s1(GdnVerifyL2Out& out) { return std::move(out.state_after_1); }
std::unique_ptr<MlxArray> gdn_l2_take_s2(GdnVerifyL2Out& out) { return std::move(out.state_after_2); }

}  // namespace oxil::bridge
