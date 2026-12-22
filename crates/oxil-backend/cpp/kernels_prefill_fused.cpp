#include "kernels.hpp"
#include "kernels_moe_common.hpp"
#include "kernels_pillar_c.hpp"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// O(N) permutation inverse kernel: inv[order[i]] = i (replaces a full O(N log N) GPU radix sort).
const std::string kInvertPermSrc = R"(
  const uint i = threadgroup_position_in_grid.x * 256u + thread_index_in_threadgroup;
  if (i < uint(n_elem)) {
    inv_order[order[i]] = int(i);
  }
)";

// 1-launch MoE small-batch (n_elem <= 64) stable rank-sort + inverse perm + vectorized x gather!
// Replaces 7 MLX ops (argsort, astype, inv, take, astype, floor_divide, take) -> -2.4 ms/step!
const std::string kMoeSortGatherSmallSrc = R"(
  const uint p = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint n_elem = uint(params[0]);
  const uint k_top = uint(params[1]);
  const uint h = uint(params[2]);

  threadgroup I vals[64];
  threadgroup uint src_pos;
  if (tid < n_elem) vals[tid] = flat_idx[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < n_elem) {
    const I my_v = vals[tid];
    uint rank = 0u;
    for (uint j = 0u; j < n_elem; ++j) {
      const I ov = vals[j];
      if (ov < my_v || (ov == my_v && j < tid)) ++rank;
    }
    if (rank == p) src_pos = tid;
    if (p == 0u) {
      sorted_idx[rank] = my_v;
      inv_order[tid] = int(rank);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tok = src_pos / k_top;
  const device T* x_src = x + size_t(tok) * size_t(h);
  device T* x_dst = sorted_x + size_t(p) * size_t(h);
  if ((h & 3u) == 0u) {
    const uint h4 = h >> 2u;
    for (uint i = tid; i < h4; i += 256u) {
      ((device vec<T, 4>*)x_dst)[i] = ((const device vec<T, 4>*)x_src)[i];
    }
  } else {
    for (uint i = tid; i < h; i += 256u) x_dst[i] = x_src[i];
  }
)";

// 1-launch MoE small-batch (SEQ_L <= 8, SEQ_L * TOPK <= 64) fused router softmax + top-K +
// norm + stable rank-sort + inverse perm + vectorized x gather!
// Replaces 13 MLX ops/layer (-480 launches/step across 40 layers) with exact L=1 tie-breaking!
const std::string kMoeRouteSortSmallSrc = R"(
  const uint p = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint h = uint(params_in[0]);
  const uint seq_l = uint(params_in[1]);
  const uint n_elem = seq_l * uint(TOPK);

  threadgroup uint32_t vals[64];
  threadgroup uint src_pos;

  if (sg < seq_l) {
    oxil_router_topk_tg<T, NE, TOPK>(
        router_logits + size_t(sg) * size_t(NE),
        lane,
        vals + sg * uint(TOPK),
        scores + size_t(sg) * size_t(TOPK),
        p == 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < n_elem) {
    const uint32_t my_v = vals[tid];
    uint rank = 0u;
    for (uint j = 0u; j < n_elem; ++j) {
      const uint32_t ov = vals[j];
      if (ov < my_v || (ov == my_v && j < tid)) ++rank;
    }
    if (rank == p) src_pos = tid;
    if (p == 0u) {
      sorted_idx[rank] = my_v;
      inv_order[tid] = int(rank);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tok = src_pos / uint(TOPK);
  const device T* x_src = x + size_t(tok) * size_t(h);
  device T* x_dst = sorted_x + size_t(p) * size_t(h);
  if ((h & 3u) == 0u) {
    const uint h4 = h >> 2u;
    for (uint i = tid; i < h4; i += 256u) {
      ((device vec<T, 4>*)x_dst)[i] = ((const device vec<T, 4>*)x_src)[i];
    }
  } else {
    for (uint i = tid; i < h; i += 256u) x_dst[i] = x_src[i];
  }
)";

// Fused MoE prefill unsort + top-k weighted sum + sigmoid-gated shared expert add.
// Eliminates 2x argsort + [1, L, 8, H] intermediate write/reads (~140 MB DRAM/layer x 40 = 5.6 GB!).
const std::string kMoeUnsortCombineSrc = R"(
  const uint tok = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint h = threadgroup_position_in_grid.x * 256u + tid;

  threadgroup int pos_s[TOPK];
  threadgroup float sc_s[TOPK];
  threadgroup float sh_gate_s;

  if (tid < uint(TOPK)) {
    const size_t idx = size_t(tok) * size_t(TOPK) + size_t(tid);
    pos_s[tid] = inv_order[idx];
    sc_s[tid] = float(scores[idx]);
  }
  if (tid == 0u) {
    const float g = float(sh_gate_logit[tok]);
    const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
    const T sy = T(metal::precise::divide(1.0f, float(e)));
    sh_gate_s = float((g < 0.0f) ? sy : T(1.0f - float(sy)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (h >= uint(H)) return;
  float acc = 0.0f;
  for (int j = 0; j < TOPK; ++j) {
    const float yv = float(sorted_y[size_t(pos_s[j]) * size_t(H) + size_t(h)]);
    acc += float(T(yv * sc_s[j]));
  }
  const float sh = float(T(sh_gate_s * float(shared_out[size_t(tok) * size_t(H) + size_t(h)])));
  out[size_t(tok) * size_t(H) + size_t(h)] = T(float(T(acc)) + sh);
)";

// Fused Hyper-Connection residual inject + zero-centered per-stream RMSNorm for prefill.
// Emits (updated_hyper, normed) in a single pass, saving 16 MB DRAM read per block x 79 = 1.26 GB/chunk.
const std::string kHcInjectNormSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tok = row / uint(HC);
  const uint s = row % uint(HC);
  constexpr int PER = (H + 255) / 256;

  threadgroup float part[8];
  const float w_inj = float(inj[size_t(tok) * size_t(HC) + size_t(s)]);
  const device T* h_in = hyper_in + size_t(row) * size_t(H);
  const device T* br = branch + size_t(tok) * size_t(H);
  const device T* nw = hc_norm + size_t(s) * size_t(H);
  device T* u_out = updated + size_t(row) * size_t(H);
  device T* n_out = normed + size_t(row) * size_t(H);

  float yv[PER];
  float ss = 0.0f;
  for (int i = 0; i < PER; ++i) {
    const int k = int(t) + i * 256;
    if (k < H) {
      const float prod = float(T(float(br[k]) * w_inj));
      const T y = T(float(h_in[k]) + prod);
      u_out[k] = y;
      const float yf = float(y);
      yv[i] = yf;
      ss += yf * yf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += part[i];
  const float inv = metal::rsqrt(tot / float(H) + eps);
  for (int i = 0; i < PER; ++i) {
    const int k = int(t) + i * 256;
    if (k < H) {
      n_out[k] = T(yv[i] * inv * (1.0f + float(nw[k])));
    }
  }
)";

// Parallel 1-launch GDN prefill/tree verify prep (B=1, L >= 1, kernel_size=4, head_dim=128).
// Parallel across ALL tokens (grid.z = L) and ALL heads (grid.y = 2*HK + HV):
// supports both linear (trunk_len == l_seq) and 2-branch speculative trees (trunk_len < l_seq)
// with zero sequential barriers and 0-ULP identical math on shared trunk tokens!
const std::string kGdnPrefillPrepSrc = R"(
  const uint tg = threadgroup_position_in_grid.y;
  const uint tok = threadgroup_position_in_grid.z;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  threadgroup float part[4];

  const uint c = tg * uint(D) + t;
  const size_t st_stride = size_t(CONV_DIM);
  const size_t f_stride = size_t(CONV_DIM + Z_DIM + 2 * HV);
  const uint trunk_len = uint(tree_params[1]);
  const int fork_idx = tree_params[2];

  float x0, x1, x2;
  if (tok < trunk_len) {
    x0 = (tok >= 3u)
        ? float(fused[size_t(tok - 3u) * f_stride + size_t(c)])
        : float(conv_state[size_t(tok) * st_stride + size_t(c)]);
    x1 = (tok >= 2u)
        ? float(fused[size_t(tok - 2u) * f_stride + size_t(c)])
        : float(conv_state[size_t(tok + 1u) * st_stride + size_t(c)]);
    x2 = (tok >= 1u)
        ? float(fused[size_t(tok - 1u) * f_stride + size_t(c)])
        : float(conv_state[size_t(tok + 2u) * st_stride + size_t(c)]);
  } else {
    const int alt_off = int(tok - trunk_len);
    const int tp0 = fork_idx + 1 + alt_off - 3;
    const int tp1 = fork_idx + 1 + alt_off - 2;
    const int tp2 = fork_idx + 1 + alt_off - 1;
    x0 = (alt_off >= 3)
        ? float(fused[size_t(tok - 3u) * f_stride + size_t(c)])
        : ((tp0 >= 0) ? float(fused[size_t(tp0) * f_stride + size_t(c)])
                      : float(conv_state[size_t(3 + tp0) * st_stride + size_t(c)]));
    x1 = (alt_off >= 2)
        ? float(fused[size_t(tok - 2u) * f_stride + size_t(c)])
        : ((tp1 >= 0) ? float(fused[size_t(tp1) * f_stride + size_t(c)])
                      : float(conv_state[size_t(3 + tp1) * st_stride + size_t(c)]));
    x2 = (alt_off >= 1)
        ? float(fused[size_t(tok - 1u) * f_stride + size_t(c)])
        : ((tp2 >= 0) ? float(fused[size_t(tp2) * f_stride + size_t(c)])
                      : float(conv_state[size_t(3 + tp2) * st_stride + size_t(c)]));
  }
  const float x3 = float(fused[size_t(tok) * f_stride + size_t(c)]);

  if (tok == 0u && trunk_len < 3u) {
    for (uint s = 0u; s + trunk_len < 3u; ++s) {
      new_conv[size_t(s) * st_stride + size_t(c)] =
          conv_state[size_t(s + trunk_len) * st_stride + size_t(c)];
    }
  }
  if (tok < trunk_len && tok + 3u >= trunk_len) {
    new_conv[size_t(tok + 3u - trunk_len) * st_stride + size_t(c)] = T(x3);
  }

  const size_t w_off = size_t(c) * 4u;
  const float y = float(T(
      x0 * float(conv_w[w_off]) + x1 * float(conv_w[w_off + 1u])
      + x2 * float(conv_w[w_off + 2u]) + x3 * float(conv_w[w_off + 3u])));
  const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(y)));
  const float sig_y = (y < 0.0f) ? ey : (1.0f - ey);
  const float yt = float(T(y * sig_y));

  if (tg < uint(HK)) {
    float ss = simd_sum(yt * yt);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < uint(D / 32); ++s) tot += part[s];
    const float inv = metal::rsqrt(tot + 1e-6f);
    const float q_unit = float(T(yt * inv));
    q_out[(size_t(tok) * size_t(HK) + size_t(tg)) * size_t(D) + size_t(t)] =
        T(q_unit * float(T(metal::rsqrt(float(D)))));
  } else if (tg < uint(2 * HK)) {
    float ss = simd_sum(yt * yt);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < uint(D / 32); ++s) tot += part[s];
    const float inv = metal::rsqrt(tot + 1e-6f);
    k_out[(size_t(tok) * size_t(HK) + size_t(tg - uint(HK))) * size_t(D) + size_t(t)] =
        T(yt * inv);
  } else {
    v_out[(size_t(tok) * size_t(HV) + size_t(tg - uint(2 * HK))) * size_t(D) + size_t(t)] = T(yt);
  }

  if (tg == 0u) {
    const device T* f_tok = fused + size_t(tok) * f_stride;
    for (uint h = t; h < uint(HV); h += uint(D)) {
      const float b_raw = float(f_tok[size_t(CONV_DIM + Z_DIM) + size_t(h)]);
      const float a_raw = float(f_tok[size_t(CONV_DIM + Z_DIM + HV) + size_t(h)]);
      const float eb = 1.0f / (1.0f + metal::precise::exp(metal::abs(b_raw)));
      beta_out[size_t(tok) * size_t(HV) + size_t(h)] = T((b_raw < 0.0f) ? eb : (1.0f - eb));
      const float sum_t = float(T(a_raw + float(dt_bias[h])));
      const float sp_f = (sum_t > 0.0f)
          ? (sum_t + metal::precise::log(1.0f + metal::precise::exp(-sum_t)))
          : metal::precise::log(1.0f + metal::precise::exp(sum_t));
      g_out[size_t(tok) * size_t(HV) + size_t(h)] =
          metal::precise::exp(-metal::precise::exp(float(a_log[h])) * float(T(sp_f)));
    }
  }
)";

}  // namespace

std::unique_ptr<MoeSortOut> op_moe_sort_tokens_with_inv(
    const MlxArray& x,
    const MlxArray& indices) {
  static const auto k_inv = mx::fast::metal_kernel(
      "oxil_invert_perm", {"order", "n_elem"}, {"inv_order"}, kInvertPermSrc);
  static const auto k_small = mx::fast::metal_kernel(
      "oxil_moe_sort_gather_small", {"x", "flat_idx", "params"},
      {"sorted_x", "sorted_idx", "inv_order"}, kMoeSortGatherSmallSrc);

  int k = indices.inner.shape(-1);
  mx::array flat_idx = mx::contiguous(mx::reshape(indices.inner, {-1}));
  int n_elem = static_cast<int>(flat_idx.size());
  int h = x.inner.shape(-1);
  if (n_elem > 0 && n_elem <= 64 && k > 0 && h > 0) {
    mx::array x_c = mx::contiguous(x.inner);
    std::int32_t p_vals[3] = {
        static_cast<std::int32_t>(n_elem), static_cast<std::int32_t>(k), static_cast<std::int32_t>(h)};
    mx::array params(p_vals, mx::Shape{3}, mx::int32);
    auto outs = k_small(
        {x_c, flat_idx, params},
        {mx::Shape{n_elem, 1, h}, mx::Shape{n_elem}, mx::Shape{n_elem}},
        {x_c.dtype(), flat_idx.dtype(), mx::int32},
        {256, n_elem, 1},
        {256, 1, 1},
        {{"T", x_c.dtype()}, {"I", flat_idx.dtype()}},
        std::nullopt,
        false,
        {});
    auto out = std::make_unique<MoeSortOut>();
    out->sorted_x = std::make_unique<MlxArray>(std::move(outs.at(0)));
    out->sorted_idx = std::make_unique<MlxArray>(std::move(outs.at(1)));
    out->inv_order = std::make_unique<MlxArray>(std::move(outs.at(2)));
    return out;
  }

  mx::array order = mx::astype(mx::argsort(flat_idx), mx::uint32);

  mx::array n_arr(static_cast<std::int32_t>(n_elem), mx::int32);
  int grid_x = ((n_elem + 255) / 256) * 256;
  mx::array inv_order = k_inv(
      {order, n_arr},
      {mx::Shape{n_elem}},
      {mx::int32},
      {grid_x, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {}).at(0);

  mx::array sorted_idx = mx::take(flat_idx, order, 0);
  int flat_tokens = static_cast<int>(x.inner.size() / static_cast<std::size_t>(x.inner.shape(-1)));
  mx::array x_flat = mx::reshape(x.inner, {flat_tokens, 1, x.inner.shape(-1)});
  mx::array tok_idx = mx::floor_divide(mx::astype(order, mx::int32), mx::array(k));
  mx::array sorted_x = mx::take(x_flat, tok_idx, 0);

  auto out = std::make_unique<MoeSortOut>();
  out->sorted_x = std::make_unique<MlxArray>(std::move(sorted_x));
  out->sorted_idx = std::make_unique<MlxArray>(std::move(sorted_idx));
  out->inv_order = std::make_unique<MlxArray>(std::move(inv_order));
  return out;
}

std::unique_ptr<MoeSortOut> op_moe_route_and_sort_small(
    const MlxArray& x,
    const MlxArray& router_logits,
    std::int32_t top_k) {
  static const auto k_route_sort = mx::fast::metal_kernel(
      "oxil_moe_route_sort_small_v2",
      {"x", "router_logits", "params_in"},
      {"sorted_x", "sorted_idx", "inv_order", "scores"},
      kMoeRouteSortSmallSrc,
      kMoeHeader);

  mx::Dtype dt = x.inner.dtype();
  if (x.inner.ndim() != 3 || router_logits.inner.ndim() != 3 ||
      x.inner.shape(0) != 1 || router_logits.inner.shape(0) != 1 ||
      x.inner.shape(1) != router_logits.inner.shape(1) || router_logits.inner.dtype() != dt) {
    throw std::invalid_argument("op_moe_route_and_sort_small expects [1, L, H] and [1, L, NE] of matching dtype");
  }
  int seq_l = x.inner.shape(1);
  int h = x.inner.shape(2);
  int ne = router_logits.inner.shape(2);
  int tk = static_cast<int>(top_k);
  int n_elem = seq_l * tk;
  if (seq_l <= 0 || seq_l > 8 || tk <= 0 || tk > 16 || tk > ne || n_elem > 64 ||
      ne <= 0 || ne > 4096 || ne % 128 != 0 || h <= 0) {
    throw std::invalid_argument("op_moe_route_and_sort_small dimension constraints violated");
  }
  mx::array x_c = mx::contiguous(x.inner);
  mx::array l_c = mx::contiguous(router_logits.inner);
  std::int32_t p_vals[2] = {static_cast<std::int32_t>(h), static_cast<std::int32_t>(seq_l)};
  mx::array params_arr(p_vals, mx::Shape{2}, mx::int32);
  auto outs = k_route_sort(
      {x_c, l_c, params_arr},
      {mx::Shape{n_elem, 1, h}, mx::Shape{n_elem}, mx::Shape{n_elem}, mx::Shape{1, seq_l, tk}},
      {dt, mx::uint32, mx::int32, dt},
      {256, n_elem, 1},
      {256, 1, 1},
      {{"T", dt}, {"NE", ne}, {"TOPK", tk}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MoeSortOut>();
  out->sorted_x = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->sorted_idx = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->inv_order = std::make_unique<MlxArray>(std::move(outs.at(2)));
  out->scores = std::make_unique<MlxArray>(std::move(outs.at(3)));
  return out;
}

std::unique_ptr<MlxArray> moe_sort_take_x(MoeSortOut& out) { return std::move(out.sorted_x); }
std::unique_ptr<MlxArray> moe_sort_take_idx(MoeSortOut& out) { return std::move(out.sorted_idx); }
std::unique_ptr<MlxArray> moe_sort_take_inv(MoeSortOut& out) { return std::move(out.inv_order); }
std::unique_ptr<MlxArray> moe_sort_take_scores(MoeSortOut& out) { return std::move(out.scores); }

std::unique_ptr<MlxArray> op_moe_unsort_combine_prefill(
    const MlxArray& sorted_y,
    const MlxArray& inv_order,
    const MlxArray& scores,
    const MlxArray& shared_out,
    const MlxArray& shared_gate_logit) {
  static const auto k_comb = mx::fast::metal_kernel(
      "oxil_moe_unsort_combine",
      {"sorted_y", "inv_order", "scores", "shared_out", "sh_gate_logit"},
      {"out"},
      kMoeUnsortCombineSrc);

  mx::Dtype dt = sorted_y.inner.dtype();
  const auto& sh_shape = shared_out.inner.shape();
  int b = sh_shape[0];
  int l = sh_shape[1];
  int h = sh_shape[2];
  int top_k = scores.inner.shape(-1);
  int n_tok = b * l;
  int grid_x = ((h + 255) / 256) * 256;

  mx::array sy_c = mx::contiguous(mx::reshape(sorted_y.inner, {-1, h}));
  mx::array inv_c = mx::contiguous(inv_order.inner);
  mx::array sc_c = mx::contiguous(scores.inner);
  mx::array sh_c = mx::contiguous(shared_out.inner);
  mx::array sg_c = mx::contiguous(mx::reshape(shared_gate_logit.inner, {n_tok}));

  auto outs = k_comb(
      {sy_c, inv_c, sc_c, sh_c, sg_c},
      {mx::Shape{b, l, h}},
      {dt},
      {grid_x, n_tok, 1},
      {256, 1, 1},
      {{"T", dt}, {"H", h}, {"TOPK", top_k}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_hc_inject_and_norm(
    const MlxArray& hyper_in,
    const MlxArray& branch,
    const MlxArray& inj,
    const MlxArray& hc_norm,
    float eps) {
  static const auto k_in = mx::fast::metal_kernel(
      "oxil_hc_inject_norm",
      {"hyper_in", "branch", "inj", "hc_norm", "eps"},
      {"updated", "normed"},
      kHcInjectNormSrc);

  mx::Dtype dt = hyper_in.inner.dtype();
  const auto& shape = hyper_in.inner.shape();
  int b = shape[0];
  int l = shape[1];
  int total = shape[2];
  int h = branch.inner.shape(2);
  int hc = total / h;
  int n_rows = b * l * hc;

  mx::array eps_arr(eps, mx::float32);
  auto outs = k_in(
      {mx::contiguous(hyper_in.inner), mx::contiguous(branch.inner),
       mx::contiguous(inj.inner), mx::contiguous(hc_norm.inner), eps_arr},
      {shape, shape},
      {dt, dt},
      {256, n_rows, 1},
      {256, 1, 1},
      {{"T", dt}, {"HC", hc}, {"H", h}},
      std::nullopt,
      false,
      {});
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  pair->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return pair;
}

std::unique_ptr<GdnDecodePrepOut> op_gdn_prefill_prep_tree(
    const MlxArray& conv_state,
    const MlxArray& fused_qkvzba,
    const MlxArray& conv_weight,
    const MlxArray& a_log,
    const MlxArray& dt_bias,
    std::int32_t num_k_heads,
    std::int32_t num_v_heads,
    std::int32_t head_dim,
    std::int32_t z_dim,
    std::int32_t trunk_len,
    std::int32_t fork_idx) {
  static const auto k_prep = mx::fast::metal_kernel(
      "oxil_gdn_prefill_prep",
      {"conv_state", "fused", "conv_w", "a_log", "dt_bias", "tree_params"},
      {"new_conv", "q_out", "k_out", "v_out", "g_out", "beta_out"},
      kGdnPrefillPrepSrc);

  int hk = num_k_heads, hv = num_v_heads, d = head_dim;
  if (d != 32 && d != 64 && d != 96 && d != 128) {
    throw std::invalid_argument("op_gdn_prefill_prep requires head_dim in {32, 64, 96, 128}");
  }
  int conv_dim = (2 * hk + hv) * d;
  int n_tgs = 2 * hk + hv;
  int l_seq = fused_qkvzba.inner.shape(1);
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (tl < 1 || tl > l_seq || fi < 0 || fi >= tl) {
    throw std::invalid_argument("op_gdn_prefill_prep_tree invalid trunk_len / fork_idx");
  }
  mx::Dtype dt = fused_qkvzba.inner.dtype();
  std::int32_t tp_vals[3] = {static_cast<std::int32_t>(l_seq), trunk_len, fork_idx};
  mx::array tp_arr(tp_vals, mx::Shape{3}, mx::int32);
  auto outs = k_prep(
      {mx::contiguous(conv_state.inner), mx::contiguous(fused_qkvzba.inner),
       mx::contiguous(conv_weight.inner), mx::contiguous(a_log.inner),
       mx::contiguous(dt_bias.inner), tp_arr},
      {mx::Shape{1, 3, conv_dim}, mx::Shape{1, l_seq, hk, d}, mx::Shape{1, l_seq, hk, d},
       mx::Shape{1, l_seq, hv, d}, mx::Shape{1, l_seq, hv}, mx::Shape{1, l_seq, hv}},
      {dt, dt, dt, dt, mx::float32, dt},
      {d, n_tgs, l_seq},
      {d, 1, 1},
      {{"T", dt}, {"HK", hk}, {"HV", hv}, {"D", d},
       {"CONV_DIM", conv_dim}, {"Z_DIM", static_cast<int>(z_dim)}},
      std::nullopt,
      false,
      {});

  auto out = std::make_unique<GdnDecodePrepOut>();
  out->conv_state = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->q_norm = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->k_norm = std::make_unique<MlxArray>(std::move(outs.at(2)));
  out->values = std::make_unique<MlxArray>(std::move(outs.at(3)));
  out->decay = std::make_unique<MlxArray>(std::move(outs.at(4)));
  out->beta = std::make_unique<MlxArray>(std::move(outs.at(5)));
  return out;
}

std::unique_ptr<GdnDecodePrepOut> op_gdn_prefill_prep(
    const MlxArray& conv_state,
    const MlxArray& fused_qkvzba,
    const MlxArray& conv_weight,
    const MlxArray& a_log,
    const MlxArray& dt_bias,
    std::int32_t num_k_heads,
    std::int32_t num_v_heads,
    std::int32_t head_dim,
    std::int32_t z_dim) {
  int l_seq = fused_qkvzba.inner.shape(1);
  return op_gdn_prefill_prep_tree(
      conv_state, fused_qkvzba, conv_weight, a_log, dt_bias, num_k_heads, num_v_heads, head_dim,
      z_dim, static_cast<std::int32_t>(l_seq), 0);
}

}  // namespace oxil::bridge
