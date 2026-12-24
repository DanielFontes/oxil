#include "kernels_pillar_c.hpp"
#include "kernels_tq4_common.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Pack [..., D] (D % 64 == 0) into Block-H64 TQ4: codes [..., D/2] uint8 + scales [..., D/64] fp16.
// Runtime params = [total_blks, blks_per_vec, block_offset].
const std::string kTq4PackSrc = R"(
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  const uint blks_per_vec = uint(params[1]);
  const uint blk_offset = uint(params[2]);
  if (blk_id >= total_blks) return;

  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  float a = float(x[base]);
  float b = float(x[base + 1u]);
  const float ss = simd_sum(a * a + b * b);
  const float sigma = metal::sqrt(ss / 64.0f) + 1e-8f;
  const half s_f16 = half(metal::min(sigma, 65504.0f));
  const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);

  const uint local_blk = (blk_id % blks_per_vec) + blk_offset;
  const uint g0 = local_blk * 64u + lane * 2u;
  a = a * inv_s * oxil_tq4_sign(g0);
  b = b * inv_s * oxil_tq4_sign(g0 + 1u);
  oxil_fwht64(a, b, lane);

  const uint8_t c0 = oxil_tq4_quantize(a);
  const uint8_t c1 = oxil_tq4_quantize(b);
  codes[size_t(blk_id) * 32u + size_t(lane)] = uint8_t(c0 | (c1 << 4));
  if (lane == 0) scales[blk_id] = s_f16;
)";

// Unpack Block-H64 TQ4 codes [..., D/2] + scales [..., D/64] back to [..., D] (BF16 or FP32).
const std::string kTq4UnpackSrc = R"(
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  const uint blks_per_vec = uint(params[1]);
  const uint blk_offset = uint(params[2]);
  if (blk_id >= total_blks) return;

  const uint8_t packed = codes[size_t(blk_id) * 32u + size_t(lane)];
  const float s = float(scales[blk_id]);
  float a = kTq4Centroids[packed & 0x0Fu] * s;
  float b = kTq4Centroids[packed >> 4] * s;
  oxil_fwht64(a, b, lane);

  const uint local_blk = (blk_id % blks_per_vec) + blk_offset;
  const uint g0 = local_blk * 64u + lane * 2u;
  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  out[base] = T(a * oxil_tq4_sign(g0));
  out[base + 1u] = T(b * oxil_tq4_sign(g0 + 1u));
)";

// 1-launch fused SSD stitch: dequant INT8 k_rope(64) + NeoX RoPE(offset) + Block-H64 TQ4 pack +
// assemble with static k_nope_tq4(192) -> [1, n_kv, L, 128] uint8 + [1, n_kv, L, 4] fp16.
// Replaces 5 MLX/Metal launches and 3 intermediate allocations per chunk-layer!
const std::string kTq4RerotateAssembleSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.y * 4u + sg;
  const uint total_rows = uint(params[0]);
  const uint seq_len = uint(params[1]);
  const int pos_offset = params[2];
  if (row >= total_rows) return;

  const uint tok = row % seq_len;
  const device int8_t* qi = k_rope_i8 + size_t(row) * 64u;
  const float sc0 = float(k_rope_s[size_t(row) * 2u]);
  const float sc1 = float(k_rope_s[size_t(row) * 2u + 1u]);
  const float x0 = float(bfloat(float(qi[lane]) * sc0));
  const float x1 = float(bfloat(float(qi[lane + 32u]) * sc1));

  const float inv_freq = metal::precise::exp2(float(lane) * neg_log2_step);
  const float angle = float(pos_offset + int(tok)) * inv_freq;
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  const float r0 = float(bfloat(x0 * c - x1 * s));
  const float r1 = float(bfloat(x0 * s + x1 * c));

  const ushort src0 = ushort((lane & 15u) * 2u);
  const ushort src1 = src0 + 1u;
  const float a0 = simd_shuffle(r0, src0);
  const float b0 = simd_shuffle(r0, src1);
  const float a1 = simd_shuffle(r1, src0);
  const float b1 = simd_shuffle(r1, src1);
  float a = (lane < 16u) ? a0 : a1;
  float b = (lane < 16u) ? b0 : b1;
  const float ss = simd_sum(a * a + b * b);
  const float sigma = metal::sqrt(ss / 64.0f) + 1e-8f;
  const half s_f16 = half(metal::min(sigma, 65504.0f));
  const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
  a = a * inv_s * oxil_tq4_sign(lane * 2u);
  b = b * inv_s * oxil_tq4_sign(lane * 2u + 1u);
  oxil_fwht64(a, b, lane);

  device uint8_t* oc = out_codes + size_t(row) * 128u;
  const device uint8_t* nc = k_nope_codes + size_t(row) * 96u;
  oc[lane] = uint8_t(oxil_tq4_quantize(a) | (oxil_tq4_quantize(b) << 4));
  oc[32u + lane] = nc[lane];
  oc[64u + lane] = nc[32u + lane];
  oc[96u + lane] = nc[64u + lane];
  if (lane == 0u) {
    device half* os = out_scales + size_t(row) * 4u;
    const device half* ns = k_nope_scales + size_t(row) * 3u;
    os[0] = s_f16;
    os[1] = ns[0];
    os[2] = ns[1];
    os[3] = ns[2];
  }
)";

}  // namespace

std::unique_ptr<MlxArrayPair> op_tq4_pack(const MlxArray& x, std::int32_t block_offset) {
  static const auto k_pack = mx::fast::metal_kernel(
      "oxil_tq4_pack", {"x", "params"}, {"codes", "scales"}, kTq4PackSrc, kTq4Header);

  mx::Shape in_shape = x.inner.shape();
  int d = in_shape.back();
  if (d % 64 != 0) {
    throw std::invalid_argument("op_tq4_pack requires last dim divisible by 64");
  }
  int blks_per_vec = d / 64;
  int total_blks = static_cast<int>(x.inner.size() / 64);

  mx::Shape code_shape = in_shape;
  code_shape.back() = d / 2;
  mx::Shape scale_shape = in_shape;
  scale_shape.back() = blks_per_vec;

  std::int32_t p[3] = {total_blks, blks_per_vec, block_offset};
  mx::array params(p, mx::Shape{3}, mx::int32);
  int n_tgs = (total_blks + 3) / 4;
  if (n_tgs < 1) n_tgs = 1;

  auto outs = k_pack(
      {x.inner, params},
      {code_shape, scale_shape},
      {mx::uint8, mx::float16},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {{"T", x.inner.dtype()}},
      std::nullopt, false, {});
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  pair->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return pair;
}

std::unique_ptr<MlxArray> op_tq4_unpack(
    const MlxArray& codes,
    const MlxArray& scales,
    std::int32_t block_offset,
    bool out_bf16) {
  static const auto k_unpack = mx::fast::metal_kernel(
      "oxil_tq4_unpack", {"codes", "scales", "params"}, {"out"}, kTq4UnpackSrc, kTq4Header);

  mx::Shape out_shape = codes.inner.shape();
  int d = out_shape.back() * 2;
  out_shape.back() = d;
  int blks_per_vec = d / 64;
  int total_blks = static_cast<int>(scales.inner.size());

  std::int32_t p[3] = {total_blks, blks_per_vec, block_offset};
  mx::array params(p, mx::Shape{3}, mx::int32);
  int n_tgs = (total_blks + 3) / 4;
  if (n_tgs < 1) n_tgs = 1;
  mx::Dtype dt = out_bf16 ? mx::bfloat16 : mx::float32;

  auto outs = k_unpack(
      {codes.inner, scales.inner, params},
      {out_shape},
      {dt},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {{"T", dt}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_tq4_rerotate_assemble(
    const MlxArray& k_rope_i8,
    const MlxArray& k_rope_scales,
    const MlxArray& k_nope_codes,
    const MlxArray& k_nope_scales,
    std::int32_t offset,
    float rope_theta) {
  static const auto k_stitch = mx::fast::metal_kernel(
      "oxil_tq4_rerotate_assemble_256",
      {"k_rope_i8", "k_rope_s", "k_nope_codes", "k_nope_scales", "params", "neg_log2_step"},
      {"out_codes", "out_scales"},
      kTq4RerotateAssembleSrc,
      kTq4Header);

  mx::Shape rs = k_rope_i8.inner.shape();
  if (rs.size() != 4 || rs[0] != 1 || rs[3] != 64 || k_nope_codes.inner.shape(3) != 96) {
    throw std::invalid_argument("op_tq4_rerotate_assemble requires [1, n_kv, L, 64] + [1, n_kv, L, 96]");
  }
  int n_kv = rs[1];
  int seq_len = rs[2];
  int total_rows = n_kv * seq_len;
  std::int32_t p[3] = {total_rows, seq_len, offset};
  mx::array p_arr(p, mx::Shape{3}, mx::int32);
  float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(rope_theta)) / 32.0);
  mx::array step_arr(neg_log2_step, mx::float32);
  int n_tgs = (total_rows + 3) / 4;
  if (n_tgs < 1) n_tgs = 1;

  auto outs = k_stitch(
      {mx::contiguous(k_rope_i8.inner), mx::contiguous(k_rope_scales.inner),
       mx::contiguous(k_nope_codes.inner), mx::contiguous(k_nope_scales.inner), p_arr, step_arr},
      {mx::Shape{1, n_kv, seq_len, 128}, mx::Shape{1, n_kv, seq_len, 4}},
      {mx::uint8, mx::float16},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {},
      std::nullopt,
      false,
      {});
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  pair->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return pair;
}

}  // namespace oxil::bridge
