#include "kernels_pillar_c.hpp"

#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// 1-launch Metal DFlash2 K-tap grouped causal dynamic convolution (exact FP32 accumulation).
const std::string kDflashGroupedConvSrc = R"(
  const uint pos = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  for (uint c = t; c < uint(H); c += 256u) {
    const uint g = c / uint(GS);
    float acc = 0.0f;
    for (uint j = 0u; j < uint(TAPS); ++j) {
      if (pos >= j) {
        const float coef = float(base[size_t(j) * size_t(H) + size_t(c)])
            + float(delta[(size_t(pos) * size_t(TAPS) + size_t(j)) * size_t(G) + size_t(g)]);
        acc += coef * float(x[size_t(pos - j) * size_t(H) + size_t(c)]);
      }
    }
    out[size_t(pos) * size_t(H) + size_t(c)] = T(acc);
  }
)";

// Stage 1 exact GPU Top-16 across V <= 262,144 split into 64 tiles/row (448 TGs for S=7).
// Each thread holds <= 16 values in registers + 16-bit taken mask; lower token ID wins ties.
const std::string kDflashTopk16Stage1Src = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint tile = threadgroup_position_in_grid.z;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint V = uint(V_DIM);
  const uint chunk = (V + 63u) / 64u;
  const uint start = tile * chunk;
  const uint end = min(start + chunk, V);
  const device T* x_row = logits + size_t(row) * size_t(V);

  float vals[16];
  uint ids[16];
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    const uint j = start + t + i * 256u;
    if (j < end) {
      const float v = float(x_row[j]);
      vals[i] = isfinite(v) ? v : -INFINITY;
      ids[i] = j;
    } else {
      vals[i] = -INFINITY;
      ids[i] = 0xffffffffu;
    }
  }

  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bslot = 16u;
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        const float v = vals[i];
        const uint id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
          bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) {
      tg_v[sg] = sg_best;
      tg_id[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -INFINITY;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) {
        tg_v[0] = gv;
        tg_id[0] = gid;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = tg_id[0];
    if (bslot < 16u && bi == win_id) taken |= (1u << bslot);
    if (t == 0u) {
      const size_t dst = (size_t(row) * 64u + size_t(tile)) * 16u + size_t(rank);
      tile_vals[dst] = tg_v[0];
      tile_ids[dst] = win_id;
    }
  }
)";

// Stage 2 exact GPU Top-16 merge of 64 * 16 = 1024 tile winners (4 items/thread, 7 TGs total).
const std::string kDflashTopk16Stage2Src = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const size_t base = size_t(row) * 1024u;
  const float out_mult = params[0];
  const float softcap = params[1];

  float vals[4];
  uint ids[4];
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const size_t idx = base + size_t(t) + size_t(i) * 256u;
    vals[i] = tile_vals[idx];
    ids[i] = tile_ids[idx];
  }

  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    uint bslot = 4u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        const float v = vals[i];
        const uint id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
          bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) {
      tg_v[sg] = sg_best;
      tg_id[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -INFINITY;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) {
        tg_v[0] = gv;
        tg_id[0] = gid;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = tg_id[0];
    if (bslot < 4u && bi == win_id) taken |= (1u << bslot);
    if (t == 0u) {
      float scaled = tg_v[0] * out_mult;
      if (softcap > 0.0f) scaled = metal::tanh(scaled / softcap) * softcap;
      const size_t dst = size_t(row) * 16u + size_t(rank);
      out_ids[dst] = int(win_id);
      out_vals[dst] = scaled;
    }
  }
)";

// 1-launch zero-flush Metal DFlash2 CandidateSelector bilinear pair scorer directly consuming
// GPU cand_ids [S, K] (eliminating CPU roundtrip + 2x 127 MB codebook CB flushes!).
const std::string kDflashPairFromCandsSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint idx = threadgroup_position_in_grid.y * 8u + sg;
  const uint total = uint(S * K * K);
  if (idx >= total) return;

  const uint c = idx % uint(K);
  const uint tmp = idx / uint(K);
  const uint p = tmp % uint(K);
  const uint s = tmp / uint(K);

  const size_t pid = (s == 0u)
      ? size_t(anchor_buf[0])
      : size_t(cand_ids[size_t(s - 1u) * size_t(K) + size_t(p)]);
  const size_t sid = size_t(cand_ids[size_t(s) * size_t(K) + size_t(c)]);
  const device T* pr = pred_cb + pid * size_t(R);
  const device T* sr = succ_cb + sid * size_t(R);
  const device T* hp = h_proj + size_t(s) * size_t(R);

  float acc = 0.0f;
  for (uint r = lane; r < uint(R); r += 32u) {
    const float scaled = float(T(float(pr[r]) * float(hp[r])));
    acc += scaled * float(sr[r]);
  }
  acc = simd_sum(acc);
  if (lane == 0) out[idx] = acc;
)";

mx::array one_row_view(const mx::array& mat) {
  mx::Shape stop = mat.shape();
  stop[0] = 1;
  return mx::slice(mat, mx::Shape{0, 0}, stop);
}

}  // namespace

std::unique_ptr<MlxArray> op_dflash_grouped_conv(
    const MlxArray& x,
    const MlxArray& delta_f32,
    const MlxArray& base_f32,
    std::int32_t taps,
    std::int32_t num_groups,
    std::int32_t group_size) {
  static const auto k_conv = mx::fast::metal_kernel(
      "oxil_dflash_grouped_conv", {"x", "delta", "base"}, {"out"}, kDflashGroupedConvSrc);
  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1) {
    throw std::invalid_argument("op_dflash_grouped_conv expects x shape [1, L, H]");
  }
  int l = x.inner.shape(1);
  int h = x.inner.shape(2);
  if (h != num_groups * group_size || taps <= 0) {
    throw std::invalid_argument("op_dflash_grouped_conv invalid group dimensions");
  }
  mx::array x_c = mx::contiguous(x.inner);
  mx::array d_c = mx::contiguous(mx::astype(delta_f32.inner, mx::float32));
  mx::array b_c = mx::contiguous(mx::astype(base_f32.inner, mx::float32));
  auto outs = k_conv(
      {x_c, d_c, b_c}, {mx::Shape{1, l, h}}, {x.inner.dtype()}, {256, l, 1}, {256, 1, 1},
      {{"T", x.inner.dtype()}, {"H", h}, {"G", int(num_groups)}, {"GS", int(group_size)},
       {"TAPS", int(taps)}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<DFlashSelectOut> op_dflash_select_gpu(
    const MlxArray& logits,
    const MlxArray& h_proj,
    const MlxArray& pred_cb,
    const MlxArray& succ_cb,
    std::int32_t anchor_id,
    float out_mult,
    float softcap) {
  static const auto k_s1 = mx::fast::metal_kernel(
      "oxil_dflash_topk16_s1", {"logits"}, {"tile_vals", "tile_ids"}, kDflashTopk16Stage1Src);
  static const auto k_s2 = mx::fast::metal_kernel(
      "oxil_dflash_topk16_s2", {"tile_vals", "tile_ids", "params"}, {"out_ids", "out_vals"},
      kDflashTopk16Stage2Src);
  static const auto k_pair = mx::fast::metal_kernel(
      "oxil_dflash_pair_from_cands", {"cand_ids", "anchor_buf", "h_proj", "pred_cb", "succ_cb"},
      {"out"}, kDflashPairFromCandsSrc);

  if (logits.inner.ndim() != 3 || logits.inner.shape(0) != 1) {
    throw std::invalid_argument("op_dflash_select_gpu expects logits [1, S, V]");
  }
  int s = logits.inner.shape(1);
  int v = logits.inner.shape(2);
  if (v <= 0 || v > 262144) {
    throw std::invalid_argument("op_dflash_select_gpu requires 1 <= V <= 262144");
  }
  int r = h_proj.inner.shape(1);
  mx::Dtype ldt = logits.inner.dtype();
  mx::Dtype cdt = pred_cb.inner.dtype();
  mx::array l_c = mx::contiguous(logits.inner);
  mx::array hp_c = mx::contiguous(mx::astype(h_proj.inner, cdt));
  float p_host[2] = {out_mult, softcap};
  mx::array params(p_host, mx::Shape{2}, mx::float32);
  mx::array anchor_arr(&anchor_id, mx::Shape{1}, mx::int32);

  auto s1 = k_s1(
      {l_c}, {mx::Shape{s, 64, 16}, mx::Shape{s, 64, 16}}, {mx::float32, mx::uint32},
      {256, s, 64}, {256, 1, 1}, {{"T", ldt}, {"V_DIM", v}}, std::nullopt, false, {});
  auto s2 = k_s2(
      {s1.at(0), s1.at(1), params}, {mx::Shape{s, 16}, mx::Shape{s, 16}}, {mx::int32, mx::float32},
      {256, s, 1}, {256, 1, 1}, {}, std::nullopt, false, {});

  int total = s * 16 * 16;
  int tgs = (total + 7) / 8;
  auto pair = k_pair(
      {s2.at(0), anchor_arr, hp_c, one_row_view(pred_cb.inner), one_row_view(succ_cb.inner)},
      {mx::Shape{s, 16, 16}}, {mx::float32}, {32, tgs * 8, 1}, {32, 8, 1},
      {{"T", cdt}, {"S", s}, {"K", 16}, {"R", r}}, std::nullopt, false, {});

  auto out = std::make_unique<DFlashSelectOut>();
  out->cand_ids = std::make_unique<MlxArray>(std::move(s2.at(0)));
  out->unary_logits = std::make_unique<MlxArray>(std::move(s2.at(1)));
  out->pair_scores = std::make_unique<MlxArray>(std::move(pair.at(0)));
  return out;
}

std::unique_ptr<MlxArray> dflash_sel_take_ids(DFlashSelectOut& out) { return std::move(out.cand_ids); }
std::unique_ptr<MlxArray> dflash_sel_take_unary(DFlashSelectOut& out) { return std::move(out.unary_logits); }
std::unique_ptr<MlxArray> dflash_sel_take_pair(DFlashSelectOut& out) { return std::move(out.pair_scores); }

}  // namespace oxil::bridge
