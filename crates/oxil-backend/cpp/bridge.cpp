#include "bridge.hpp"
#include "kernels_pillar_c.hpp"
#include "mlx/config.h"
#include "mlx/version.h"

#include <algorithm>
#include <atomic>
#ifdef __APPLE__
#include <Availability.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/utsname.h>
#include <utility>
#include <variant>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

mx::Shape to_shape(rust::Slice<const std::int32_t> dims) {
  mx::Shape shape;
  shape.reserve(dims.size());
  for (std::int32_t d : dims) {
    shape.push_back(d);
  }
  return shape;
}

std::size_t checked_shape_size(rust::Slice<const std::int32_t> dims) {
  std::size_t total = 1;
  for (std::int32_t d : dims) {
    if (d < 0) {
      throw std::invalid_argument("tensor dimension must be non-negative");
    }
    total *= static_cast<std::size_t>(d);
  }
  return total;
}

}  // namespace

rust::String mlx_version() {
  const char* v = mx::version();
  return v ? rust::String::lossy(v) : rust::String();
}
rust::String mlx_compiled_version() {
#if defined(MLX_VERSION_MAJOR) && defined(MLX_VERSION_MINOR) && defined(MLX_VERSION_PATCH)
  return rust::String(
      std::to_string(MLX_VERSION_MAJOR) + "." + std::to_string(MLX_VERSION_MINOR) + "." +
      std::to_string(MLX_VERSION_PATCH));
#else
  return rust::String("");
#endif
}
std::uint64_t recommended_working_set_bytes() {
  if (!mx::is_available(mx::Device::gpu)) {
    return 0;
  }
  const auto& info = mx::device_info(mx::Device::gpu);
  auto it = info.find("max_recommended_working_set_size");
  if (it != info.end()) {
    if (const auto* ws = std::get_if<std::size_t>(&it->second)) {
      return static_cast<std::uint64_t>(*ws);
    }
  }
  return 0;
}

namespace {
std::atomic<bool> g_gpu_inited{false};
}  // namespace

bool gpu_is_available() {
  static std::once_flag env_tune_once;
  std::call_once(env_tune_once, []() {
    // Prevent libmlx's default 50 MB per-CB cap from splitting MoE `switch_gate_up` (268 MB) and
    // `switch_down` (134 MB) into 80 separate command buffers per decode step while preserving the
    // default 50-ops cap for immediate GPU launch latency. User-provided env overrides always win.
    if (std::getenv("MLX_MAX_MB_PER_BUFFER") == nullptr) {
      mx::config::update("MLX_MAX_MB_PER_BUFFER", 4096);
    }
    if (std::getenv("MLX_METAL_FAST_SYNCH") == nullptr) {
      mx::config::update("MLX_METAL_FAST_SYNCH", 1);
    }
    if (std::getenv("MLX_ENABLE_TF32") == nullptr) {
      mx::config::update("MLX_ENABLE_TF32", 0);
    }
  });
  bool ok = mx::is_available(mx::Device::gpu);
  if (ok) {
    static std::once_flag init_mem_once;
    std::call_once(init_mem_once, []() {
      // Scale freed MLX allocator cache and per-CB buffer ceiling by GPU working set so 24 GB Macs
      // (`ws <= 20 GiB`) flush prefill sub-steps promptly instead of hoarding multi-GB transient
      // buffers inside `phys_footprint`.
      const std::uint64_t ws = recommended_working_set_bytes();
      constexpr std::uint64_t kGiB = 1024ULL << 20;
      if (ws > 0 && ws <= 20ULL * kGiB && std::getenv("MLX_MAX_MB_PER_BUFFER") == nullptr) {
        mx::config::update("MLX_MAX_MB_PER_BUFFER", 512);
      }
      const std::size_t cache_limit = (ws > 0 && ws <= 20ULL * kGiB)
                                          ? (128ULL << 20)
                                          : (ws > 0 && ws <= 24ULL * kGiB)
                                                ? (256ULL << 20)
                                                : (ws > 0 && ws <= 40ULL * kGiB)
                                                      ? (512ULL << 20)
                                                      : (1024ULL << 20);
      mx::set_cache_limit(cache_limit);
      // On macOS 15+ (Darwin >= 24) built with macOS 15+ SDK, Direct Metal (`oxil-metal`,
      // Metal 3 or Metal 4) owns sharded `MTLResidencySet`s for static weights. Leaving libmlx's
      // wired_limit at 0 avoids a second competing 30+ GB MLX Metal 3 residency set fighting
      // `oxil-metal` under tight RAM (which caused a 200-500 ms/step eviction storm in v0.1.8).
      const bool direct_metal_active = []() {
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
        const char* no_dir = std::getenv("OXIL_NO_DIRECT_QWEN4");
        if (no_dir && (std::strcmp(no_dir, "1") == 0 || std::strcmp(no_dir, "true") == 0 ||
                       std::strcmp(no_dir, "TRUE") == 0)) {
          return false;
        }
        struct utsname u{};
        if (uname(&u) != 0) return false;
        return std::atoi(u.release) >= 24;
#else
        return false;
#endif
      }();
      const char* no_wired = std::getenv("OXIL_NO_MLX_WIRED");
      const bool skip_wired =
          direct_metal_active || (no_wired && no_wired[0] != '\0' && no_wired[0] != '0');
      if (ws > 0 && !skip_wired) {
        mx::set_wired_limit(static_cast<std::size_t>((ws * 85ULL) / 100ULL));
      }
      g_gpu_inited.store(true, std::memory_order_release);
    });
  }
  return ok;
}
std::uint64_t active_memory_bytes() {
  if (!g_gpu_inited.load(std::memory_order_acquire)) return 0;
  return static_cast<std::uint64_t>(mx::get_active_memory());
}
std::uint64_t peak_memory_bytes() { return static_cast<std::uint64_t>(mx::get_peak_memory()); }
void reset_peak_memory() { mx::reset_peak_memory(); }

void clear_gpu_cache() {
  mx::synchronize();
  mx::clear_cache();
}

void eval_array(const MlxArray& arr) { mx::eval(std::vector<mx::array>{arr.inner}); }
void synchronize_default_stream() { mx::synchronize(); }

std::unique_ptr<SafetensorsMap> load_safetensors_file(rust::Str path) {
  auto loaded = mx::load_safetensors(std::string(path));
  auto map = std::make_unique<SafetensorsMap>();
  map->tensors = std::move(loaded.first);
  return map;
}

rust::Vec<rust::String> safetensors_keys(const SafetensorsMap& map) {
  rust::Vec<rust::String> out;
  out.reserve(map.tensors.size());
  for (const auto& entry : map.tensors) {
    out.push_back(rust::String(entry.first));
  }
  return out;
}

bool safetensors_contains(const SafetensorsMap& map, rust::Str key) {
  return map.tensors.find(std::string(key)) != map.tensors.end();
}

std::unique_ptr<MlxArray> safetensors_take(SafetensorsMap& map, rust::Str key) {
  auto it = map.tensors.find(std::string(key));
  if (it == map.tensors.end()) {
    throw std::out_of_range("missing tensor key in safetensors shard: " + std::string(key));
  }
  mx::array arr = std::move(it->second);
  map.tensors.erase(it);
  return std::make_unique<MlxArray>(std::move(arr));
}

std::unique_ptr<SafetensorsMap> safetensors_map_new() {
  return std::make_unique<SafetensorsMap>();
}

void safetensors_map_insert(SafetensorsMap& map, rust::Str key, const MlxArray& arr) {
  map.tensors.insert_or_assign(std::string(key), arr.inner);
}

void save_safetensors_file(rust::Str path, const SafetensorsMap& map) {
  std::vector<mx::array> to_eval;
  to_eval.reserve(map.tensors.size());
  for (const auto& entry : map.tensors) {
    to_eval.push_back(entry.second);
  }
  if (!to_eval.empty()) {
    mx::eval(to_eval);
  }
  mx::save_safetensors(std::string(path), map.tensors);
}

namespace {

const char* safetensors_dtype_str(mx::Dtype dt) {
  if (dt == mx::uint8) return "U8";
  if (dt == mx::int8) return "I8";
  if (dt == mx::float16) return "F16";
  if (dt == mx::bfloat16) return "BF16";
  if (dt == mx::float32) return "F32";
  if (dt == mx::int32) return "I32";
  if (dt == mx::int64) return "I64";
  if (dt == mx::uint32) return "U32";
  if (dt == mx::uint64) return "U64";
  if (dt == mx::uint16) return "U16";
  if (dt == mx::int16) return "I16";
  if (dt == mx::bool_) return "BOOL";
  if (dt == mx::float64) return "F64";
  throw std::invalid_argument("unsupported safetensors dtype");
}

}  // namespace

std::unique_ptr<SafetensorsExport> safetensors_prepare_export(SafetensorsMap& map) {
  std::vector<std::string> keys;
  keys.reserve(map.tensors.size());
  for (const auto& entry : map.tensors) keys.push_back(entry.first);
  std::sort(keys.begin(), keys.end());

  auto exp = std::make_unique<SafetensorsExport>();
  exp->arrays.reserve(keys.size());
  for (const auto& key : keys) exp->arrays.push_back(map.tensors.at(key));
  if (!exp->arrays.empty()) mx::eval(exp->arrays);
  std::vector<mx::array> fixups;
  for (auto& a : exp->arrays) {
    if (!a.flags().row_contiguous) {
      a = mx::contiguous(a);
      fixups.push_back(a);
    }
  }
  if (!fixups.empty()) mx::eval(fixups);

  exp->ptrs.reserve(keys.size());
  exp->nbytes.reserve(keys.size());
  std::string hdr = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const mx::array& arr = exp->arrays[i];
    std::uint64_t nb = static_cast<std::uint64_t>(arr.nbytes());
    exp->ptrs.push_back((nb > 0) ? reinterpret_cast<std::uint64_t>(arr.data<std::uint8_t>()) : 0ULL);
    exp->nbytes.push_back(nb);
    if (i > 0) hdr.push_back(',');
    hdr += "\"" + keys[i] + "\":{\"dtype\":\"" + safetensors_dtype_str(arr.dtype()) + "\",\"shape\":[";
    const auto& sh = arr.shape();
    for (std::size_t j = 0; j < sh.size(); ++j) {
      if (j > 0) hdr.push_back(',');
      hdr += std::to_string(sh[j]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + ",";
    offset += nb;
    hdr += std::to_string(offset) + "]}";
  }
  hdr.push_back('}');
  while ((8 + hdr.size()) % 16 != 0) hdr.push_back(' ');
  exp->header_json = std::move(hdr);
  return exp;
}

rust::String safetensors_export_header(const SafetensorsExport& exp) { return rust::String(exp.header_json); }
std::size_t safetensors_export_count(const SafetensorsExport& exp) { return exp.ptrs.size(); }
std::uint64_t safetensors_export_ptr(const SafetensorsExport& exp, std::size_t idx) { return exp.ptrs.at(idx); }
std::uint64_t safetensors_export_nbytes(const SafetensorsExport& exp, std::size_t idx) { return exp.nbytes.at(idx); }

std::unique_ptr<MlxArray> pair_take_first(MlxArrayPair& pair) {
  if (!pair.first) {
    throw std::runtime_error("first tensor already moved from pair");
  }
  return std::move(pair.first);
}

std::unique_ptr<MlxArray> pair_take_second(MlxArrayPair& pair) {
  if (!pair.second) {
    throw std::runtime_error("second tensor already moved from pair");
  }
  return std::move(pair.second);
}

std::unique_ptr<MlxArray> array_from_f32(
    rust::Slice<const float> data,
    rust::Slice<const std::int32_t> shape) {
  if (checked_shape_size(shape) != data.size()) {
    throw std::invalid_argument("f32 data length does not match shape product");
  }
  return std::make_unique<MlxArray>(mx::array(data.data(), to_shape(shape), mx::float32));
}

std::unique_ptr<MlxArray> array_from_i32(
    rust::Slice<const std::int32_t> data,
    rust::Slice<const std::int32_t> shape) {
  if (checked_shape_size(shape) != data.size()) {
    throw std::invalid_argument("i32 data length does not match shape product");
  }
  return std::make_unique<MlxArray>(mx::array(data.data(), to_shape(shape), mx::int32));
}

std::unique_ptr<MlxArray> array_from_i64(
    rust::Slice<const std::int64_t> data,
    rust::Slice<const std::int32_t> shape) {
  if (checked_shape_size(shape) != data.size()) {
    throw std::invalid_argument("i64 data length does not match shape product");
  }
  return std::make_unique<MlxArray>(mx::array(data.data(), to_shape(shape), mx::int64));
}

std::unique_ptr<MlxArray> array_zeros_like_dtype(
    rust::Slice<const std::int32_t> shape,
    const MlxArray& dtype_ref) {
  return std::make_unique<MlxArray>(mx::zeros(to_shape(shape), dtype_ref.inner.dtype()));
}

std::unique_ptr<MlxArray> array_zeros_f32(rust::Slice<const std::int32_t> shape) {
  return std::make_unique<MlxArray>(mx::zeros(to_shape(shape), mx::float32));
}

std::unique_ptr<MlxArray> array_zeros_dtype(
    rust::Slice<const std::int32_t> shape,
    std::int32_t dtype_code) {
  mx::Dtype dt = mx::float32;
  switch (dtype_code) {
    case 0: dt = mx::float32; break;
    case 1: dt = mx::bfloat16; break;
    case 2: dt = mx::float16; break;
    case 3: dt = mx::uint8; break;
    default: throw std::invalid_argument("unknown dtype_code for array_zeros_dtype");
  }
  return std::make_unique<MlxArray>(mx::zeros(to_shape(shape), dt));
}

std::unique_ptr<MlxArray> array_clone(const MlxArray& arr) {
  return std::make_unique<MlxArray>(arr.inner);
}

rust::Vec<float> array_to_f32(const MlxArray& arr) {
  mx::array flat = (arr.inner.is_available() && arr.inner.dtype() == mx::float32 &&
                    arr.inner.flags().row_contiguous)
      ? arr.inner
      : mx::contiguous(mx::astype(arr.inner, mx::float32));
  if (!flat.is_available()) mx::eval(std::vector<mx::array>{flat});
  const float* ptr = flat.data<float>();
  rust::Vec<float> out;
  out.reserve(flat.size());
  for (std::size_t i = 0; i < flat.size(); ++i) {
    out.push_back(ptr[i]);
  }
  return out;
}

rust::Vec<std::int64_t> array_to_i64(const MlxArray& arr) {
  if (arr.inner.is_available() && arr.inner.flags().row_contiguous) {
    if (arr.inner.dtype() == mx::int32) {
      const std::int32_t* ptr = arr.inner.data<std::int32_t>();
      rust::Vec<std::int64_t> out;
      out.reserve(arr.inner.size());
      for (std::size_t i = 0; i < arr.inner.size(); ++i) {
        out.push_back(static_cast<std::int64_t>(ptr[i]));
      }
      return out;
    }
    if (arr.inner.dtype() == mx::uint32) {
      const std::uint32_t* ptr = arr.inner.data<std::uint32_t>();
      rust::Vec<std::int64_t> out;
      out.reserve(arr.inner.size());
      for (std::size_t i = 0; i < arr.inner.size(); ++i) {
        out.push_back(static_cast<std::int64_t>(ptr[i]));
      }
      return out;
    }
  }
  mx::array flat = (arr.inner.is_available() && arr.inner.dtype() == mx::int64 &&
                    arr.inner.flags().row_contiguous)
      ? arr.inner
      : mx::contiguous(mx::astype(arr.inner, mx::int64));
  if (!flat.is_available()) mx::eval(std::vector<mx::array>{flat});
  const std::int64_t* ptr = flat.data<std::int64_t>();
  rust::Vec<std::int64_t> out;
  out.reserve(flat.size());
  for (std::size_t i = 0; i < flat.size(); ++i) {
    out.push_back(ptr[i]);
  }
  return out;
}

rust::Vec<std::int32_t> array_shape(const MlxArray& arr) {
  const mx::Shape& s = arr.inner.shape();
  rust::Vec<std::int32_t> out;
  out.reserve(s.size());
  for (int dim : s) {
    out.push_back(static_cast<std::int32_t>(dim));
  }
  return out;
}

std::uint64_t array_nbytes(const MlxArray& arr) {
  return static_cast<std::uint64_t>(arr.inner.nbytes());
}

std::unique_ptr<MlxArray> op_reshape(const MlxArray& arr, rust::Slice<const std::int32_t> shape) {
  return std::make_unique<MlxArray>(mx::reshape(arr.inner, to_shape(shape)));
}

std::unique_ptr<MlxArray> op_transpose(const MlxArray& arr, rust::Slice<const std::int32_t> axes) {
  std::vector<int> perm(axes.begin(), axes.end());
  return std::make_unique<MlxArray>(mx::transpose(arr.inner, std::move(perm)));
}

std::unique_ptr<MlxArray> op_slice(
    const MlxArray& arr,
    rust::Slice<const std::int32_t> start,
    rust::Slice<const std::int32_t> stop) {
  return std::make_unique<MlxArray>(mx::slice(arr.inner, to_shape(start), to_shape(stop)));
}

std::unique_ptr<MlxArray> op_concat2(const MlxArray& a, const MlxArray& b, std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::concatenate(std::vector<mx::array>{a.inner, b.inner}, axis));
}

std::unique_ptr<MlxArray> op_tile(const MlxArray& arr, rust::Slice<const std::int32_t> reps) {
  std::vector<int> r(reps.begin(), reps.end());
  return std::make_unique<MlxArray>(mx::tile(arr.inner, std::move(r)));
}

std::unique_ptr<MlxArray> op_expand_dims(const MlxArray& arr, std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::expand_dims(arr.inner, axis));
}

std::unique_ptr<MlxArray> op_squeeze(const MlxArray& arr, std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::squeeze(arr.inner, axis));
}

std::unique_ptr<MlxArray> op_take_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::take(arr.inner, indices.inner, axis));
}

std::unique_ptr<MlxArray> op_take_along_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::take_along_axis(arr.inner, indices.inner, axis));
}

std::unique_ptr<MlxArray> op_cast_f32(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::astype(arr.inner, mx::float32));
}

std::unique_ptr<MlxArray> op_cast_like(const MlxArray& arr, const MlxArray& target) {
  return std::make_unique<MlxArray>(mx::astype(arr.inner, target.inner.dtype()));
}

std::unique_ptr<MlxArray> op_scatter_add_rows(
    const MlxArray& base,
    const MlxArray& row_indices,
    const MlxArray& values) {
  mx::array vals = mx::astype(values.inner, base.inner.dtype());
  mx::array updated = mx::scatter_add(
      base.inner,
      row_indices.inner,
      mx::expand_dims(vals, 1),
      0);
  return std::make_unique<MlxArray>(std::move(updated));
}

rust::Vec<std::int32_t> op_argmax_tokens(const MlxArray& logits) {
  mx::array idx = mx::contiguous(mx::astype(mx::argmax(logits.inner, -1), mx::int32));
  mx::eval(std::vector<mx::array>{idx});
  const std::int32_t* ptr = idx.data<std::int32_t>();
  rust::Vec<std::int32_t> out;
  out.reserve(idx.size());
  for (std::size_t i = 0; i < idx.size(); ++i) {
    out.push_back(ptr[i]);
  }
  return out;
}

}  // namespace oxil::bridge
