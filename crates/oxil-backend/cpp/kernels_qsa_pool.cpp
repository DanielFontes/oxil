#include "kernels_pillar_c.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// 1-launch fused QSA aligned block pooling + zero-centered RMSNorm + NeoX RoPE (D=128, rope=64).
// Replaces 15 MLX ops during BOTH cold prefill and cold SSD resume!
const std::string kQsaPoolAlignedSrc = R"(
  const uint blk = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint n_blk = uint(params[0]);
  const int blk_off = params[1];
  const uint compress = uint(params[2]);
  if (blk >= n_blk) return;

  const size_t base = size_t(blk) * size_t(compress) * 128u;
  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
  for (uint t = 0u; t < compress; ++t) {
    const device T* rk = raw_keys + base + size_t(t) * 128u;
    m0 += float(rk[lane]);
    m1 += float(rk[lane + 32u]);
    m2 += float(rk[lane + 64u]);
    m3 += float(rk[lane + 96u]);
  }
  const float inv_c = 1.0f / float(compress);
  float y0 = float(T(m0 * inv_c));
  float y1 = float(T(m1 * inv_c));
  float y2 = float(T(m2 * inv_c));
  float y3 = float(T(m3 * inv_c));

  const float ss = simd_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
  const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
  y0 = float(T(y0 * inv_rms * (1.0f + float(k_ln[lane]))));
  y1 = float(T(y1 * inv_rms * (1.0f + float(k_ln[lane + 32u]))));
  y2 = float(T(y2 * inv_rms * (1.0f + float(k_ln[lane + 64u]))));
  y3 = float(T(y3 * inv_rms * (1.0f + float(k_ln[lane + 96u]))));

  const float pos = float(blk_off + int(blk)) * float(compress);
  const float inv_freq = metal::precise::exp2(float(lane) * neg_log2_step);
  const float angle = pos * inv_freq;
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);

  device T* dst = out + size_t(blk) * 128u;
  dst[lane] = T(y0 * c - y1 * s);
  dst[lane + 32u] = T(y0 * s + y1 * c);
  dst[lane + 64u] = T(y2);
  dst[lane + 96u] = T(y3);
)";

// 1-launch fused Quest super-page bounds: [k_min(128) | k_max(128) | r_max_rope(32)].
// Replaces 11 MLX ops during BOTH cold prefill and cold SSD resume!
const std::string kQsaBuildQuestPagesSrc = R"(
  const uint lp = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint start_page = uint(params[0]);
  const uint n_pages = uint(params[1]);
  const uint page_blk = uint(params[2]);
  if (lp >= n_pages) return;

  const size_t blk0 = size_t(start_page + lp) * size_t(page_blk);
  float mn0 = INFINITY, mn1 = INFINITY, mn2 = INFINITY, mn3 = INFINITY;
  float mx0 = -INFINITY, mx1 = -INFINITY, mx2 = -INFINITY, mx3 = -INFINITY;
  float rmax = 0.0f;

  for (uint b = 0u; b < page_blk; ++b) {
    const device T* kp = k_pool + (blk0 + size_t(b)) * 128u;
    const float v0 = float(kp[lane]);
    const float v1 = float(kp[lane + 32u]);
    const float v2 = float(kp[lane + 64u]);
    const float v3 = float(kp[lane + 96u]);
    mn0 = metal::min(mn0, v0); mx0 = metal::max(mx0, v0);
    mn1 = metal::min(mn1, v1); mx1 = metal::max(mx1, v1);
    mn2 = metal::min(mn2, v2); mx2 = metal::max(mx2, v2);
    mn3 = metal::min(mn3, v3); mx3 = metal::max(mx3, v3);
    const float rad = metal::sqrt(v0 * v0 + v1 * v1);
    if (rad > rmax) rmax = rad;
  }

  device T* dst = out + size_t(lp) * 288u;
  dst[lane] = T(mn0);
  dst[lane + 32u] = T(mn1);
  dst[lane + 64u] = T(mn2);
  dst[lane + 96u] = T(mn3);
  dst[128u + lane] = T(mx0);
  dst[128u + lane + 32u] = T(mx1);
  dst[128u + lane + 64u] = T(mx2);
  dst[128u + lane + 96u] = T(mx3);
  dst[256u + lane] = T(rmax * 1.004f);
)";

}  // namespace

mx::array qsa_pool_aligned_metal_fast(
    const mx::array& slice_k,
    const mx::array& k_layernorm,
    std::int32_t block_offset,
    std::int32_t compress_ratio,
    float rope_theta,
    float eps) {
  static const auto k_pool = mx::fast::metal_kernel(
      "oxil_qsa_pool_aligned_128",
      {"raw_keys", "k_ln", "params", "neg_log2_step", "eps"},
      {"out"},
      kQsaPoolAlignedSrc);

  int new_blocks = slice_k.shape(1) / compress_ratio;
  mx::Dtype dt = slice_k.dtype();
  std::int32_t p[3] = {new_blocks, block_offset, compress_ratio};
  mx::array p_arr(p, mx::Shape{3}, mx::int32);
  float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(rope_theta)) / 32.0);
  mx::array step_arr(neg_log2_step, mx::float32);
  mx::array eps_arr(eps, mx::float32);
  int n_tgs = (new_blocks + 3) / 4;
  return k_pool(
      {mx::contiguous(slice_k), mx::contiguous(k_layernorm), p_arr, step_arr, eps_arr},
      {mx::Shape{1, 1, new_blocks, 128}},
      {dt},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {{"T", dt}},
      std::nullopt,
      false,
      {}).at(0);
}

mx::array qsa_build_quest_pages_metal_fast(
    const mx::array& pooled_keys_buf,
    std::int32_t start_page,
    std::int32_t end_page,
    std::int32_t page_blocks) {
  static const auto k_pages = mx::fast::metal_kernel(
      "oxil_qsa_build_quest_pages_128",
      {"k_pool", "params"},
      {"out"},
      kQsaBuildQuestPagesSrc);

  int n_pages = end_page - start_page;
  mx::Dtype dt = pooled_keys_buf.dtype();
  std::int32_t p[3] = {start_page, n_pages, page_blocks};
  mx::array p_arr(p, mx::Shape{3}, mx::int32);
  int n_tgs = (n_pages + 3) / 4;
  return k_pages(
      {mx::contiguous(pooled_keys_buf), p_arr},
      {mx::Shape{1, 1, n_pages, 288}},
      {dt},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {{"T", dt}},
      std::nullopt,
      false,
      {}).at(0);
}

}  // namespace oxil::bridge
