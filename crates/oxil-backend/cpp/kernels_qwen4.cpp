#include "kernels.hpp"
#include "kernels_pillar_c.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kZeroCenteredRmsNormSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  threadgroup float part[8];
  const uint g = row % uint(G);
  const device T* xp = x + size_t(row) * size_t(D);
  const device T* wp = w + size_t(g) * size_t(D);
  device T* op = out + size_t(row) * size_t(D);
  float ss = 0.0f;
  for (int k = int(t); k < D; k += 256) {
    float v = float(xp[k]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += part[i];
  const float inv = metal::rsqrt(tot / float(D) + eps);
  for (int k = int(t); k < D; k += 256) {
    op[k] = T(float(xp[k]) * inv * (1.0f + float(wp[k])));
  }
)";

const std::string kRmsNormGatedSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  threadgroup float part[4];
  const device T* xp = x + size_t(row) * size_t(D);
  const device T* gp = gate + size_t(row) * size_t(D);
  device T* op = out + size_t(row) * size_t(D);
  float ss = 0.0f;
  for (int k = int(t); k < D; k += 128) {
    float v = float(xp[k]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0] + part[1] + part[2] + part[3];
  const float inv = metal::rsqrt(tot / float(D) + eps);
  for (int k = int(t); k < D; k += 128) {
    float y = float(T(float(xp[k]) * inv * float(w[k])));
    float gv = float(gp[k]);
    float s = 1.0f / (1.0f + metal::exp(-gv));
    float act = USE_SIGMOID ? s : (gv * s);
    op[k] = T(y * act);
  }
)";

// Zero-copy strided-gate RMSNorm reading `out_gate` directly from contiguous `fused [1, L, STRIDE]`
// at `[Z_OFFSET .. Z_OFFSET + HV * D)`, eliminating MLX's implicit copy on non-contiguous gate slices.
const std::string kRmsNormGatedFusedSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  threadgroup float part[4];
  const uint seq_t = row / uint(HV);
  const uint head_h = row % uint(HV);
  const device T* xp = x + size_t(row) * size_t(D);
  const device T* gp = fused + size_t(seq_t) * size_t(FUSED_STRIDE) + size_t(Z_OFFSET) + size_t(head_h) * size_t(D);
  device T* op = out + size_t(row) * size_t(D);
  float ss = 0.0f;
  for (int k = int(t); k < D; k += 128) {
    float v = float(xp[k]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0] + part[1] + part[2] + part[3];
  const float inv = metal::rsqrt(tot / float(D) + eps);
  for (int k = int(t); k < D; k += 128) {
    float y = float(T(float(xp[k]) * inv * float(w[k])));
    float gv = float(gp[k]);
    float s = 1.0f / (1.0f + metal::exp(-gv));
    float act = USE_SIGMOID ? s : (gv * s);
    op[k] = T(y * act);
  }
)";

const std::string kHcMixStreamsSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint h_idx = threadgroup_position_in_grid.x * 256 + thread_index_in_threadgroup;
  if (h_idx >= uint(H)) return;
  const size_t base = size_t(row) * size_t(HC * H) + size_t(h_idx);
  float acc = 0.0f;
  for (int s = 0; s < HC; ++s) {
    size_t idx = base + size_t(s) * size_t(H);
    float u = float(up[idx]);
    float sig = float(T(1.0f / (1.0f + metal::exp(-u))));
    acc += float(T(sig * float(normed[idx])));
  }
  out[size_t(row) * size_t(H) + size_t(h_idx)] = T(acc / float(HC));
)";

const std::string kHcInjectSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint idx = threadgroup_position_in_grid.x * 256 + thread_index_in_threadgroup;
  const uint total = uint(HC * H);
  if (idx >= total) return;
  const uint s = idx / uint(H);
  const uint h_idx = idx % uint(H);
  const float w = float(inj[size_t(row) * size_t(HC) + size_t(s)]);
  const float b = float(branch[size_t(row) * size_t(H) + size_t(h_idx)]);
  const float prod = float(T(b * w));
  const size_t pos = size_t(row) * size_t(total) + size_t(idx);
  out[pos] = T(float(hyper_in[pos]) + prod);
)";

const std::string kHcDownSiluInjectSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint idx = threadgroup_position_in_grid.x * 256 + thread_index_in_threadgroup;
  const uint stride = uint(DOWN_DIM + HC);
  if (idx >= stride) return;
  const float inv_hc = float(T(1.0f / float(HC)));
  const float v = float(T(float(raw[size_t(row) * size_t(stride) + size_t(idx)]) * inv_hc));
  const float sig = float(T(1.0f / (1.0f + metal::exp(-v))));
  if (idx < uint(DOWN_DIM)) {
    mix_out[size_t(row) * size_t(DOWN_DIM) + size_t(idx)] = T(v * sig);
  } else {
    inj_out[size_t(row) * size_t(HC) + size_t(idx - uint(DOWN_DIM))] = T(2.0f * sig);
  }
)";

const std::string kSwigluSplitSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint idx = threadgroup_position_in_grid.x * 256 + thread_index_in_threadgroup;
  if (idx >= uint(HALF)) return;
  const size_t base = size_t(row) * size_t(HALF * 2);
  const float g = float(gate_up[base + size_t(idx)]);
  const float u = float(gate_up[base + size_t(HALF) + size_t(idx)]);
  const float sig = float(T(1.0f / (1.0f + metal::exp(-g))));
  const float silu = float(T(g * sig));
  out[size_t(row) * size_t(HALF) + size_t(idx)] = T(silu * u);
)";

// Fused 1-launch GDN decode/verify prep (L=1..8, kernel_size=4, head_dim=128).
const std::string kGdnDecodePrepSrc = R"(
  const uint tg = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  threadgroup float part[4];
  const uint c = tg * uint(D) + t;
  const size_t st_stride = size_t(CONV_DIM);
  const size_t f_stride = size_t(CONV_DIM + Z_DIM + 2 * HV);
  const uint l_seq = uint(tree_params[0]);
  const uint trunk_len = uint(tree_params[1]);
  const uint fork_idx = uint(tree_params[2]);
  const bool has_fork = (trunk_len < l_seq);
  float s0 = float(conv_state[c]);
  float s1 = float(conv_state[st_stride + c]);
  float s2 = float(conv_state[2 * st_stride + c]);
  float fs0 = 0.0f, fs1 = 0.0f, fs2 = 0.0f;
  float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f;
  const size_t w_off = size_t(c) * 4;
  const float w0 = float(conv_w[w_off]);
  const float w1 = float(conv_w[w_off + 1]);
  const float w2 = float(conv_w[w_off + 2]);
  const float w3 = float(conv_w[w_off + 3]);

  for (uint step = 0u; step < l_seq; ++step) {
    if (has_fork && step == trunk_len) {
      ts0 = s0; ts1 = s1; ts2 = s2;
      s0 = fs0; s1 = fs1; s2 = fs2;
    }
    const device T* f_tok = fused + size_t(step) * f_stride;
    const float x3 = float(f_tok[c]);
    float y = float(T(s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3));
    const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(y)));
    const float yt = float(T(y * ((y < 0.0f) ? ey : (1.0f - ey))));
    s0 = s1; s1 = s2; s2 = x3;
    if (has_fork && step == fork_idx) {
      fs0 = s0; fs1 = s1; fs2 = s2;
    }

    if (tg < uint(HK)) {
      float ss = simd_sum(yt * yt);
      if (lane == 0) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint s = 0u; s < uint(D / 32); ++s) tot += part[s];
      float inv = metal::rsqrt(tot + 1e-6f);
      float q_unit = float(T(yt * inv));
      q_out[(size_t(step) * size_t(HK) + size_t(tg)) * size_t(D) + t] = T(q_unit * float(T(metal::rsqrt(float(D)))));
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tg < uint(2 * HK)) {
      float ss = simd_sum(yt * yt);
      if (lane == 0) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint s = 0u; s < uint(D / 32); ++s) tot += part[s];
      float inv = metal::rsqrt(tot + 1e-6f);
      k_out[(size_t(step) * size_t(HK) + size_t(tg - uint(HK))) * size_t(D) + t] = T(yt * inv);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      v_out[(size_t(step) * size_t(HV) + size_t(tg - uint(2 * HK))) * size_t(D) + t] = T(yt);
    }
    if (tg == 0u) {
      for (uint h = t; h < uint(HV); h += uint(D)) {
        const float b_raw = float(f_tok[size_t(CONV_DIM + Z_DIM) + h]);
        const float a_raw = float(f_tok[size_t(CONV_DIM + Z_DIM + HV) + h]);
        const float eb = 1.0f / (1.0f + metal::precise::exp(metal::abs(b_raw)));
        beta_out[size_t(step) * size_t(HV) + h] = T((b_raw < 0.0f) ? eb : (1.0f - eb));
        const float sum_t = float(T(a_raw + float(dt_bias[h])));
        const float sp_f = (sum_t > 0.0f)
            ? (sum_t + metal::precise::log(1.0f + metal::precise::exp(-sum_t)))
            : metal::precise::log(1.0f + metal::precise::exp(sum_t));
        g_out[size_t(step) * size_t(HV) + h] =
            metal::precise::exp(-metal::precise::exp(float(a_log[h])) * float(T(sp_f)));
      }
    }
  }
  if (has_fork) {
    s0 = ts0; s1 = ts1; s2 = ts2;
  }
  new_conv[c] = T(s0);
  new_conv[st_stride + c] = T(s1);
  new_conv[2 * st_stride + c] = T(s2);
)";

}  // namespace

std::unique_ptr<MlxArray> op_zero_centered_rms_norm_metal(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t group_size,
    float eps) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_zero_centered_rms_norm", {"x", "w", "eps"}, {"out"}, kZeroCenteredRmsNormSrc);
  const auto& shape = input.inner.shape();
  int last_dim = shape.back();
  int d = (group_size > 0) ? group_size : last_dim;
  int w_groups = static_cast<int>(weight.inner.size() / static_cast<std::size_t>(d));
  int n_rows = static_cast<int>(input.inner.size() / static_cast<std::size_t>(d));
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {input.inner, weight.inner, eps_arr},
      {shape},
      {input.inner.dtype()},
      {256, n_rows, 1},
      {256, 1, 1},
      {{"T", input.inner.dtype()}, {"D", d}, {"G", w_groups}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}
std::unique_ptr<MlxArray> op_rms_norm_gated_metal(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& gate,
    float eps,
    bool use_sigmoid) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_rms_norm_gated", {"x", "w", "gate", "eps"}, {"out"}, kRmsNormGatedSrc);
  const auto& shape = input.inner.shape();
  int d = shape.back();
  int n_rows = static_cast<int>(input.inner.size() / static_cast<std::size_t>(d));
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {input.inner, weight.inner, gate.inner, eps_arr},
      {shape},
      {input.inner.dtype()},
      {128, n_rows, 1},
      {128, 1, 1},
      {{"T", input.inner.dtype()}, {"D", d}, {"USE_SIGMOID", use_sigmoid ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_rms_norm_gated_fused_metal(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& fused,
    std::int32_t z_offset,
    float eps,
    bool use_sigmoid) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_rms_norm_gated_fused", {"x", "w", "fused", "eps"}, {"out"}, kRmsNormGatedFusedSrc);
  const auto& shape = input.inner.shape();
  if (shape.size() != 4 || fused.inner.ndim() < 1) {
    throw std::invalid_argument("op_rms_norm_gated_fused_metal requires 4D input and >=1D fused");
  }
  int hv = shape.at(2);
  int d = shape.back();
  int fused_stride = fused.inner.shape().back();
  if (hv <= 0 || d <= 0 || z_offset < 0 || z_offset + hv * d > fused_stride ||
      weight.inner.size() != static_cast<std::size_t>(d)) {
    throw std::invalid_argument("op_rms_norm_gated_fused_metal invalid geometry");
  }
  int n_rows = static_cast<int>(input.inner.size() / static_cast<std::size_t>(d));
  mx::array x_c = mx::contiguous(input.inner);
  mx::array w_c = mx::contiguous(weight.inner);
  mx::array f_c = mx::contiguous(fused.inner);
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {x_c, w_c, f_c, eps_arr},
      {shape},
      {input.inner.dtype()},
      {128, n_rows, 1},
      {128, 1, 1},
      {{"T", input.inner.dtype()},
       {"D", d},
       {"HV", hv},
       {"Z_OFFSET", static_cast<int>(z_offset)},
       {"FUSED_STRIDE", fused_stride},
       {"USE_SIGMOID", use_sigmoid ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_hc_mix_streams(
    const MlxArray& up,
    const MlxArray& normed,
    std::int32_t hc_count) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_hc_mix_streams", {"up", "normed"}, {"out"}, kHcMixStreamsSrc);
  const auto& shape = up.inner.shape();
  int b = shape[0];
  int l = shape[1];
  int h = shape[2] / hc_count;
  int n_rows = b * l;
  int grid_x = ((h + 255) / 256) * 256;
  auto outs = kernel(
      {up.inner, normed.inner},
      {mx::Shape{b, l, h}},
      {up.inner.dtype()},
      {grid_x, n_rows, 1},
      {256, 1, 1},
      {{"T", up.inner.dtype()}, {"HC", static_cast<int>(hc_count)}, {"H", h}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_hc_inject(
    const MlxArray& hyper_input,
    const MlxArray& branch,
    const MlxArray& injection_weights) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_hc_inject", {"hyper_in", "branch", "inj"}, {"out"}, kHcInjectSrc);
  const auto& shape = hyper_input.inner.shape();
  int b = shape[0];
  int l = shape[1];
  int total = shape[2];
  int h = branch.inner.shape(2);
  int hc = total / h;
  int n_rows = b * l;
  int grid_x = ((total + 255) / 256) * 256;
  auto outs = kernel(
      {hyper_input.inner, branch.inner, injection_weights.inner},
      {shape},
      {hyper_input.inner.dtype()},
      {grid_x, n_rows, 1},
      {256, 1, 1},
      {{"T", hyper_input.inner.dtype()}, {"HC", hc}, {"H", h}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_hc_down_silu_inject(
    const MlxArray& raw_down_inj,
    std::int32_t down_dim,
    std::int32_t hc_count) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_hc_down_silu_inject", {"raw"}, {"mix_out", "inj_out"}, kHcDownSiluInjectSrc);
  const auto& shape = raw_down_inj.inner.shape();
  int b = shape[0];
  int l = shape[1];
  int n_rows = b * l;
  int stride = down_dim + hc_count;
  int grid_x = ((stride + 255) / 256) * 256;
  auto outs = kernel(
      {raw_down_inj.inner},
      {mx::Shape{b, l, down_dim}, mx::Shape{b, l, hc_count}},
      {raw_down_inj.inner.dtype(), raw_down_inj.inner.dtype()},
      {grid_x, n_rows, 1},
      {256, 1, 1},
      {{"T", raw_down_inj.inner.dtype()},
       {"DOWN_DIM", static_cast<int>(down_dim)},
       {"HC", static_cast<int>(hc_count)}},
      std::nullopt,
      false,
      {});
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  pair->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return pair;
}

std::unique_ptr<MlxArray> op_swiglu_split(const MlxArray& gate_up) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_swiglu_split", {"gate_up"}, {"out"}, kSwigluSplitSrc);
  mx::Shape out_shape = gate_up.inner.shape();
  int half = out_shape.back() / 2;
  out_shape.back() = half;
  int n_rows = static_cast<int>(gate_up.inner.size() / static_cast<std::size_t>(half * 2));
  int grid_x = ((half + 255) / 256) * 256;
  auto outs = kernel(
      {gate_up.inner},
      {out_shape},
      {gate_up.inner.dtype()},
      {grid_x, n_rows, 1},
      {256, 1, 1},
      {{"T", gate_up.inner.dtype()}, {"HALF", half}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_slice_update_inplace(
    MlxArray& src, const MlxArray& update,
    rust::Slice<const std::int32_t> start, rust::Slice<const std::int32_t> stop) {
  mx::Shape s_start(start.begin(), start.end());
  mx::Shape s_stop(stop.begin(), stop.end());
  mx::array moved = std::move(src.inner);
  return std::make_unique<MlxArray>(mx::slice_update(moved, update.inner, s_start, s_stop));
}

std::unique_ptr<GdnDecodePrepOut> op_gdn_decode_prep_tree(
    const MlxArray& conv_state, const MlxArray& fused_qkvzba, const MlxArray& conv_weight,
    const MlxArray& a_log, const MlxArray& dt_bias,
    std::int32_t num_k_heads, std::int32_t num_v_heads,
    std::int32_t head_dim, std::int32_t z_dim,
    std::int32_t trunk_len, std::int32_t fork_idx) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_gdn_decode_prep",
      {"conv_state", "fused", "conv_w", "a_log", "dt_bias", "tree_params"},
      {"new_conv", "q_out", "k_out", "v_out", "g_out", "beta_out"},
      kGdnDecodePrepSrc);
  int hk = num_k_heads, hv = num_v_heads, d = head_dim;
  if (d != 32 && d != 64 && d != 96 && d != 128) {
    throw std::invalid_argument("op_gdn_decode_prep requires head_dim in {32, 64, 96, 128}");
  }
  int conv_dim = (2 * hk + hv) * d, n_tgs = 2 * hk + hv;
  int l_seq = (fused_qkvzba.inner.ndim() >= 2) ? fused_qkvzba.inner.shape(1) : 1;
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (tl < 1 || tl > l_seq || fi < 0 || fi >= tl) {
    throw std::invalid_argument("op_gdn_decode_prep_tree invalid trunk_len / fork_idx");
  }
  if (l_seq >= 4) {
    return op_gdn_prefill_prep_tree(
        conv_state, fused_qkvzba, conv_weight, a_log, dt_bias, hk, hv, d, z_dim, trunk_len,
        fork_idx);
  }
  mx::Dtype dt = fused_qkvzba.inner.dtype();
  std::int32_t tp_vals[3] = {static_cast<std::int32_t>(l_seq), trunk_len, fork_idx};
  mx::array tp_arr(tp_vals, mx::Shape{3}, mx::int32);
  auto outs = kernel(
      {conv_state.inner, fused_qkvzba.inner, conv_weight.inner, a_log.inner, dt_bias.inner, tp_arr},
      {mx::Shape{1, 3, conv_dim}, mx::Shape{1, l_seq, hk, d}, mx::Shape{1, l_seq, hk, d},
       mx::Shape{1, l_seq, hv, d}, mx::Shape{1, l_seq, hv}, mx::Shape{1, l_seq, hv}},
      {dt, dt, dt, dt, mx::float32, dt},
      {d, n_tgs, 1}, {d, 1, 1},
      {{"T", dt}, {"HK", hk}, {"HV", hv}, {"D", d},
       {"CONV_DIM", conv_dim}, {"Z_DIM", static_cast<int>(z_dim)}},
      std::nullopt, false, {});
  auto out = std::make_unique<GdnDecodePrepOut>();
  out->conv_state = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->q_norm = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->k_norm = std::make_unique<MlxArray>(std::move(outs.at(2)));
  out->values = std::make_unique<MlxArray>(std::move(outs.at(3)));
  out->decay = std::make_unique<MlxArray>(std::move(outs.at(4)));
  out->beta = std::make_unique<MlxArray>(std::move(outs.at(5)));
  return out;
}

std::unique_ptr<GdnDecodePrepOut> op_gdn_decode_prep(
    const MlxArray& conv_state, const MlxArray& fused_qkvzba, const MlxArray& conv_weight,
    const MlxArray& a_log, const MlxArray& dt_bias,
    std::int32_t num_k_heads, std::int32_t num_v_heads,
    std::int32_t head_dim, std::int32_t z_dim) {
  int l_seq = (fused_qkvzba.inner.ndim() >= 2) ? fused_qkvzba.inner.shape(1) : 1;
  return op_gdn_decode_prep_tree(
      conv_state, fused_qkvzba, conv_weight, a_log, dt_bias, num_k_heads, num_v_heads, head_dim,
      z_dim, static_cast<std::int32_t>(l_seq), 0);
}

std::unique_ptr<MlxArray> gdn_prep_take_conv(GdnDecodePrepOut& out) { return std::move(out.conv_state); }
std::unique_ptr<MlxArray> gdn_prep_take_q(GdnDecodePrepOut& out) { return std::move(out.q_norm); }
std::unique_ptr<MlxArray> gdn_prep_take_k(GdnDecodePrepOut& out) { return std::move(out.k_norm); }
std::unique_ptr<MlxArray> gdn_prep_take_v(GdnDecodePrepOut& out) { return std::move(out.values); }
std::unique_ptr<MlxArray> gdn_prep_take_g(GdnDecodePrepOut& out) { return std::move(out.decay); }
std::unique_ptr<MlxArray> gdn_prep_take_beta(GdnDecodePrepOut& out) { return std::move(out.beta); }

}  // namespace oxil::bridge
