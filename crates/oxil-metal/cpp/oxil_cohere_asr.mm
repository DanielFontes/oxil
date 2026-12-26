#include "oxil_cohere_asr.hpp"
#include "oxil_context.hpp"
#include "oxil-metal/src/ffi_asr.rs.h"
#include "shaders/cohere_asr.hpp"

#include <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace oxil::metal {

namespace {

struct CohereAsrPipelines {
  id<MTLComputePipelineState> conv2d_in = nil;
  id<MTLComputePipelineState> dw_conv2d = nil;
  id<MTLComputePipelineState> pw_conv2d_silu = nil;
  id<MTLComputePipelineState> subsampler_flatten = nil;
  id<MTLComputePipelineState> bf16_linear = nil;
  id<MTLComputePipelineState> rmsnorm = nil;
  id<MTLComputePipelineState> head_norm_rope = nil;
  id<MTLComputePipelineState> swiglu = nil;
  id<MTLComputePipelineState> glu = nil;
  id<MTLComputePipelineState> dw_conv1d_bn_silu = nil;
  id<MTLComputePipelineState> kv_write = nil;
  id<MTLComputePipelineState> sdpa = nil;
  id<MTLComputePipelineState> embed_tokens = nil;
  id<MTLComputePipelineState> argmax_f32 = nil;
};

struct CohereAsrEngineImpl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  void* mmap_ptr = nullptr;
  std::size_t mmap_len = 0;
  id<MTLBuffer> weights_buf = nil;
  id<MTLBuffer> dummy_buf = nil;

  uint32_t enc_dim = 768;
  uint32_t enc_ff = 2304;
  uint32_t enc_heads = 8;
  uint32_t enc_head_dim = 96;
  uint32_t conv_kernel = 9;
  uint32_t sub_channels = 256;
  uint32_t num_mel_bins = 128;
  uint32_t dec_dim = 1024;
  uint32_t dec_ff = 3072;
  uint32_t dec_heads = 8;
  uint32_t dec_kv_heads = 4;
  uint32_t dec_head_dim = 128;
  uint32_t vocab_size = 16384;
  float rms_eps = 2.44140625e-10f;
  float rope_theta = 10000.0f;
  uint32_t eos_token_id = 3;
  uint32_t nospeech_token_id = 1;

  uint64_t conv0_w = 0, conv0_b = 0;
  uint64_t conv2_w = 0, conv2_b = 0;
  uint64_t conv3_w = 0, conv3_b = 0;
  uint64_t conv5_w = 0, conv5_b = 0;
  uint64_t conv6_w = 0, conv6_b = 0;
  uint64_t sub_out_w = 0, sub_out_b = 0;
  uint64_t enc_final_norm = 0;
  uint64_t encoder_bridge_w = 0;
  uint64_t dec_embed_w = 0;
  uint64_t dec_final_norm = 0;

  std::vector<CohereEncLayerDesc> enc_layers;
  std::vector<CohereDecLayerDesc> dec_layers;

  ~CohereAsrEngineImpl() {
    weights_buf = nil;
    dummy_buf = nil;
    if (mmap_ptr != nullptr && mmap_len > 0) {
      ::madvise(mmap_ptr, mmap_len, MADV_DONTNEED);
      ::munmap(mmap_ptr, mmap_len);
      mmap_ptr = nullptr;
      mmap_len = 0;
    }
  }
};

std::mutex& asr_mu() { static auto* m = new std::mutex(); return *m; }
auto& asr_engines() {
  static auto* m = new std::unordered_map<uint64_t, std::unique_ptr<CohereAsrEngineImpl>>();
  return *m;
}
uint64_t g_asr_next = 1;
CohereAsrPipelines& g_asr_pso = *new CohereAsrPipelines();
bool g_asr_pso_ready = false;

inline std::size_t align_page(std::size_t n) {
  constexpr std::size_t kPage = 16384u;
  return (n + kPage - 1u) & ~(kPage - 1u);
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  @autoreleasepool {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (fn == nil) {
      throw std::runtime_error(std::string("oxil-metal asr: missing kernel ") + name);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
      std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
      throw std::runtime_error(std::string("oxil-metal asr: PSO build failed ") + name + ": " + msg);
    }
    return pso;
  }
}

void ensure_pipelines(id<MTLDevice> dev) {
  if (g_asr_pso_ready) return;
  @autoreleasepool {
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeFast;
    }
#endif
    NSString* src = [NSString stringWithUTF8String:kCohereAsrShaderSource];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
      std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
      throw std::runtime_error("oxil-metal asr: Metal library compile failed: " + msg);
    }
    g_asr_pso.conv2d_in = make_pso(dev, lib, "cohere_conv2d_in");
    g_asr_pso.dw_conv2d = make_pso(dev, lib, "cohere_dw_conv2d");
    g_asr_pso.pw_conv2d_silu = make_pso(dev, lib, "cohere_pw_conv2d_silu");
    g_asr_pso.subsampler_flatten = make_pso(dev, lib, "cohere_subsampler_flatten");
    g_asr_pso.bf16_linear = make_pso(dev, lib, "cohere_bf16_linear");
    g_asr_pso.rmsnorm = make_pso(dev, lib, "cohere_rmsnorm");
    g_asr_pso.head_norm_rope = make_pso(dev, lib, "cohere_head_norm_rope");
    g_asr_pso.swiglu = make_pso(dev, lib, "cohere_swiglu");
    g_asr_pso.glu = make_pso(dev, lib, "cohere_glu");
    g_asr_pso.dw_conv1d_bn_silu = make_pso(dev, lib, "cohere_dw_conv1d_bn_silu");
    g_asr_pso.kv_write = make_pso(dev, lib, "cohere_kv_write");
    g_asr_pso.sdpa = make_pso(dev, lib, "cohere_sdpa");
    g_asr_pso.embed_tokens = make_pso(dev, lib, "cohere_embed_tokens");
    g_asr_pso.argmax_f32 = make_pso(dev, lib, "cohere_argmax_f32");
    g_asr_pso_ready = true;
  }
}

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, std::size_t bytes) {
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 16u)
                                     options:MTLResourceStorageModeShared];
  if (b == nil) {
    throw std::runtime_error("oxil-metal asr: failed to allocate MTLBuffer");
  }
  return b;
}

inline uint32_t bf16_elem(uint64_t byte_off) {
  return static_cast<uint32_t>(byte_off >> 1u);
}

void enc_linear(
    id<MTLComputeCommandEncoder> enc,
    const CohereAsrEngineImpl& e,
    id<MTLBuffer> x,
    uint64_t w_off,
    bool has_bias,
    uint64_t b_off,
    id<MTLBuffer> residual,
    id<MTLBuffer> out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float res_scale = 1.0f) {
  uint32_t p[7] = {
      M, N, K, has_bias ? 1u : 0u, residual != nil ? 1u : 0u,
      bf16_elem(w_off), has_bias ? bf16_elem(b_off) : 0u};
  [enc setComputePipelineState:g_asr_pso.bf16_linear];
  [enc setBuffer:x offset:0 atIndex:0];
  [enc setBuffer:e.weights_buf offset:0 atIndex:1];
  [enc setBuffer:(residual != nil ? residual : e.dummy_buf) offset:0 atIndex:2];
  [enc setBuffer:out offset:0 atIndex:3];
  [enc setBytes:p length:sizeof(p) atIndex:4];
  [enc setBytes:&res_scale length:sizeof(res_scale) atIndex:5];
  MTLSize tgs = MTLSizeMake((N + 3u) / 4u, M, 1);
  MTLSize tpt = MTLSizeMake(128, 1, 1);
  [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpt];
}

void enc_rmsnorm(
    id<MTLComputeCommandEncoder> enc,
    const CohereAsrEngineImpl& e,
    id<MTLBuffer> x,
    uint64_t w_off,
    id<MTLBuffer> out,
    uint32_t M,
    uint32_t D) {
  uint32_t p[3] = {M, D, bf16_elem(w_off)};
  [enc setComputePipelineState:g_asr_pso.rmsnorm];
  [enc setBuffer:x offset:0 atIndex:0];
  [enc setBuffer:e.weights_buf offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc setBytes:p length:sizeof(p) atIndex:3];
  [enc setBytes:&e.rms_eps length:sizeof(float) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void enc_head_norm_rope(
    id<MTLComputeCommandEncoder> enc,
    const CohereAsrEngineImpl& e,
    id<MTLBuffer> buf,
    uint64_t w_off,
    uint32_t M,
    uint32_t H,
    uint32_t D,
    uint32_t pos_off,
    bool apply_rope) {
  uint32_t p[6] = {M, H, D, pos_off, apply_rope ? 1u : 0u, bf16_elem(w_off)};
  float fp[2] = {e.rms_eps, e.rope_theta};
  [enc setComputePipelineState:g_asr_pso.head_norm_rope];
  [enc setBuffer:buf offset:0 atIndex:0];
  [enc setBuffer:e.weights_buf offset:0 atIndex:1];
  [enc setBytes:p length:sizeof(p) atIndex:2];
  [enc setBytes:fp length:sizeof(fp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void enc_sdpa(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> Q,
    id<MTLBuffer> K,
    id<MTLBuffer> V,
    id<MTLBuffer> out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t D,
    uint32_t pos_off,
    bool is_causal) {
  uint32_t p[7] = {q_len, kv_len, n_q, n_kv, D, pos_off, is_causal ? 1u : 0u};
  [enc setComputePipelineState:g_asr_pso.sdpa];
  [enc setBuffer:Q offset:0 atIndex:0];
  [enc setBuffer:K offset:0 atIndex:1];
  [enc setBuffer:V offset:0 atIndex:2];
  [enc setBuffer:out offset:0 atIndex:3];
  [enc setBytes:p length:sizeof(p) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(n_q, q_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void enc_swiglu(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> gate,
    id<MTLBuffer> up,
    id<MTLBuffer> out,
    uint32_t total) {
  [enc setComputePipelineState:g_asr_pso.swiglu];
  [enc setBuffer:gate offset:0 atIndex:0];
  [enc setBuffer:up offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc setBytes:&total length:sizeof(total) atIndex:3];
  [enc dispatchThreads:MTLSizeMake(total, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, total)), 1, 1)];
}

void run_decoder_pass(
    id<MTLComputeCommandEncoder> enc,
    const CohereAsrEngineImpl& e,
    id<MTLBuffer> ids_buf,
    uint32_t M,
    uint32_t pos_off,
    uint32_t enc_len,
    id<MTLBuffer> dec_x,
    id<MTLBuffer> dec_norm,
    id<MTLBuffer> dec_q,
    id<MTLBuffer> dec_k,
    id<MTLBuffer> dec_v,
    id<MTLBuffer> dec_attn,
    id<MTLBuffer> dec_ff_g,
    id<MTLBuffer> dec_ff_u,
    const std::vector<id<MTLBuffer>>& self_k,
    const std::vector<id<MTLBuffer>>& self_v,
    const std::vector<id<MTLBuffer>>& cross_k,
    const std::vector<id<MTLBuffer>>& cross_v,
    id<MTLBuffer> logits_buf,
    id<MTLBuffer> out_id_buf) {
  // 1. Embed decoder input tokens [M] -> dec_x [M, dec_dim]
  {
    uint32_t p[4] = {M, e.dec_dim, e.vocab_size, bf16_elem(e.dec_embed_w)};
    [enc setComputePipelineState:g_asr_pso.embed_tokens];
    [enc setBuffer:ids_buf offset:0 atIndex:0];
    [enc setBuffer:e.weights_buf offset:0 atIndex:1];
    [enc setBuffer:dec_x offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(e.dec_dim, M, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, e.dec_dim), 1, 1)];
  }

  const uint32_t kv_dim = e.dec_kv_heads * e.dec_head_dim;
  const uint32_t kv_total = pos_off + M;

  for (size_t li = 0; li < e.dec_layers.size(); ++li) {
    const auto& l = e.dec_layers[li];

    // Self-attention (causal GQA 8Q/4KV, QK-norm + RoPE)
    enc_rmsnorm(enc, e, dec_x, l.self_norm, dec_norm, M, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.self_q_w, false, 0, nil, dec_q, M, e.dec_dim, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.self_k_w, false, 0, nil, dec_k, M, kv_dim, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.self_v_w, false, 0, nil, dec_v, M, kv_dim, e.dec_dim);
    enc_head_norm_rope(enc, e, dec_q, l.self_q_norm, M, e.dec_heads, e.dec_head_dim, pos_off, true);
    enc_head_norm_rope(enc, e, dec_k, l.self_k_norm, M, e.dec_kv_heads, e.dec_head_dim, pos_off, true);
    {
      uint32_t kp[3] = {M, kv_dim, pos_off};
      [enc setComputePipelineState:g_asr_pso.kv_write];
      [enc setBuffer:dec_k offset:0 atIndex:0];
      [enc setBuffer:dec_v offset:0 atIndex:1];
      [enc setBuffer:self_k[li] offset:0 atIndex:2];
      [enc setBuffer:self_v[li] offset:0 atIndex:3];
      [enc setBytes:kp length:sizeof(kp) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(kv_dim, M, 1)
          threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, kv_dim), 1, 1)];
    }
    enc_sdpa(enc, dec_q, self_k[li], self_v[li], dec_attn, M, kv_total,
             e.dec_heads, e.dec_kv_heads, e.dec_head_dim, pos_off, true);
    enc_linear(enc, e, dec_attn, l.self_o_w, false, 0, dec_x, dec_x, M, e.dec_dim, e.dec_dim, 1.0f);

    // Cross-attention over cached encoder K/V (8Q/8KV, QK-norm, NO RoPE)
    enc_rmsnorm(enc, e, dec_x, l.cross_norm, dec_norm, M, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.cross_q_w, false, 0, nil, dec_q, M, e.dec_dim, e.dec_dim);
    enc_head_norm_rope(enc, e, dec_q, l.cross_q_norm, M, e.dec_heads, e.dec_head_dim, 0, false);
    enc_sdpa(enc, dec_q, cross_k[li], cross_v[li], dec_attn, M, enc_len,
             e.dec_heads, e.dec_heads, e.dec_head_dim, 0, false);
    enc_linear(enc, e, dec_attn, l.cross_o_w, false, 0, dec_x, dec_x, M, e.dec_dim, e.dec_dim, 1.0f);

    // SwiGLU FFN
    enc_rmsnorm(enc, e, dec_x, l.ffn_norm, dec_norm, M, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.ffn_gate_w, false, 0, nil, dec_ff_g, M, e.dec_ff, e.dec_dim);
    enc_linear(enc, e, dec_norm, l.ffn_up_w, false, 0, nil, dec_ff_u, M, e.dec_ff, e.dec_dim);
    enc_swiglu(enc, dec_ff_g, dec_ff_u, dec_ff_g, M * e.dec_ff);
    enc_linear(enc, e, dec_ff_g, l.ffn_down_w, false, 0, dec_x, dec_x, M, e.dec_dim, e.dec_ff, 1.0f);
  }

  // Final RMSNorm on last token row only -> tied LM head -> GPU argmax
  const std::size_t last_off = static_cast<std::size_t>(M - 1u) * e.dec_dim * sizeof(float);
  {
    uint32_t p[3] = {1u, e.dec_dim, bf16_elem(e.dec_final_norm)};
    [enc setComputePipelineState:g_asr_pso.rmsnorm];
    [enc setBuffer:dec_x offset:last_off atIndex:0];
    [enc setBuffer:e.weights_buf offset:0 atIndex:1];
    [enc setBuffer:dec_norm offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(p) atIndex:3];
    [enc setBytes:&e.rms_eps length:sizeof(float) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  enc_linear(enc, e, dec_norm, e.dec_embed_w, false, 0, nil, logits_buf, 1u, e.vocab_size, e.dec_dim);
  {
    [enc setComputePipelineState:g_asr_pso.argmax_f32];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:out_id_buf offset:0 atIndex:1];
    [enc setBytes:&e.vocab_size length:sizeof(e.vocab_size) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

} // namespace

uint64_t cohere_asr_create(const CohereAsrInitDesc& desc) {
  std::lock_guard<std::mutex> lk(asr_mu());
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    id<MTLCommandQueue> queue = ctx.queue_m3();
    ensure_pipelines(dev);

    std::string path(desc.safetensors_path.data(), desc.safetensors_path.size());
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("oxil-metal asr: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("oxil-metal asr: invalid safetensors size " + path);
    }
    auto impl = std::make_unique<CohereAsrEngineImpl>();
    impl->dev = dev;
    impl->queue = queue;
    impl->mmap_len = static_cast<std::size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, impl->mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
      throw std::runtime_error("oxil-metal asr: mmap failed for " + path);
    }
    impl->mmap_ptr = ptr;
    impl->weights_buf = [dev newBufferWithBytesNoCopy:ptr
                                               length:align_page(impl->mmap_len)
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (impl->weights_buf == nil) {
      throw std::runtime_error("oxil-metal asr: newBufferWithBytesNoCopy failed");
    }
    impl->dummy_buf = alloc_shared(dev, 64);

    impl->enc_dim = desc.enc_dim;
    impl->enc_ff = desc.enc_ff;
    impl->enc_heads = desc.enc_heads;
    impl->enc_head_dim = desc.enc_head_dim;
    impl->conv_kernel = desc.conv_kernel;
    impl->sub_channels = desc.sub_channels;
    impl->num_mel_bins = desc.num_mel_bins;
    impl->dec_dim = desc.dec_dim;
    impl->dec_ff = desc.dec_ff;
    impl->dec_heads = desc.dec_heads;
    impl->dec_kv_heads = desc.dec_kv_heads;
    impl->dec_head_dim = desc.dec_head_dim;
    impl->vocab_size = desc.vocab_size;
    impl->rms_eps = desc.rms_eps;
    impl->rope_theta = desc.rope_theta;
    impl->eos_token_id = desc.eos_token_id;
    impl->nospeech_token_id = desc.nospeech_token_id;

    impl->conv0_w = desc.conv0_w;
    impl->conv0_b = desc.conv0_b;
    impl->conv2_w = desc.conv2_w;
    impl->conv2_b = desc.conv2_b;
    impl->conv3_w = desc.conv3_w;
    impl->conv3_b = desc.conv3_b;
    impl->conv5_w = desc.conv5_w;
    impl->conv5_b = desc.conv5_b;
    impl->conv6_w = desc.conv6_w;
    impl->conv6_b = desc.conv6_b;
    impl->sub_out_w = desc.sub_out_w;
    impl->sub_out_b = desc.sub_out_b;
    impl->enc_final_norm = desc.enc_final_norm;
    impl->encoder_bridge_w = desc.encoder_bridge_w;
    impl->dec_embed_w = desc.dec_embed_w;
    impl->dec_final_norm = desc.dec_final_norm;

    impl->enc_layers.assign(desc.enc_layers.begin(), desc.enc_layers.end());
    impl->dec_layers.assign(desc.dec_layers.begin(), desc.dec_layers.end());

    const uint64_t handle = g_asr_next++;
    asr_engines().emplace(handle, std::move(impl));
    return handle;
  }
}

rust::Vec<uint32_t> cohere_asr_transcribe(
    uint64_t handle,
    rust::Slice<const float> mel_f32,
    uint32_t num_frames,
    rust::Slice<const uint32_t> prompt_ids,
    uint32_t max_tokens) {
  std::lock_guard<std::mutex> lk(asr_mu());
  auto& map = asr_engines();
  auto it = map.find(handle);
  if (it == map.end()) {
    throw std::runtime_error("oxil-metal asr: invalid handle");
  }
  const CohereAsrEngineImpl& e = *it->second;
  if (num_frames < 8u || mel_f32.size() < static_cast<std::size_t>(num_frames) * e.num_mel_bins) {
    throw std::runtime_error("oxil-metal asr: invalid mel spectrogram size");
  }
  if (prompt_ids.empty() || max_tokens == 0u) {
    return {};
  }

  @autoreleasepool {
    const uint32_t T0 = num_frames;
    const uint32_t F0 = e.num_mel_bins;
    const uint32_t T1 = (T0 - 1u) / 2u + 1u;
    const uint32_t F1 = (F0 - 1u) / 2u + 1u;
    const uint32_t T2 = (T1 - 1u) / 2u + 1u;
    const uint32_t F2 = (F1 - 1u) / 2u + 1u;
    const uint32_t T3 = (T2 - 1u) / 2u + 1u;
    const uint32_t F3 = (F2 - 1u) / 2u + 1u;
    const uint32_t C = e.sub_channels;
    const uint32_t flat_dim = C * F3;

    // 1. Upload mel spectrogram & allocate encoder scratch buffers
    id<MTLBuffer> mel_buf = alloc_shared(e.dev, static_cast<std::size_t>(T0) * F0 * sizeof(float));
    std::memcpy([mel_buf contents], mel_f32.data(), static_cast<std::size_t>(T0) * F0 * sizeof(float));

    id<MTLBuffer> s1 = alloc_shared(e.dev, static_cast<std::size_t>(C) * T1 * F1 * sizeof(float));
    id<MTLBuffer> s2a = alloc_shared(e.dev, static_cast<std::size_t>(C) * T2 * F2 * sizeof(float));
    id<MTLBuffer> s2b = alloc_shared(e.dev, static_cast<std::size_t>(C) * T2 * F2 * sizeof(float));
    id<MTLBuffer> s3a = alloc_shared(e.dev, static_cast<std::size_t>(C) * T3 * F3 * sizeof(float));
    id<MTLBuffer> s3b = alloc_shared(e.dev, static_cast<std::size_t>(C) * T3 * F3 * sizeof(float));
    id<MTLBuffer> flat_buf = alloc_shared(e.dev, static_cast<std::size_t>(T3) * flat_dim * sizeof(float));

    id<MTLBuffer> enc_x = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_norm = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_q = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_k = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_v = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_attn = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * sizeof(float));
    id<MTLBuffer> enc_ff_g = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_ff * sizeof(float));
    id<MTLBuffer> enc_ff_u = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_ff * sizeof(float));
    id<MTLBuffer> enc_conv2 = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.enc_dim * 2u * sizeof(float));
    id<MTLBuffer> enc_proj = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.dec_dim * sizeof(float));

    // Precomputed cross-attention K/V for all decoder layers
    std::vector<id<MTLBuffer>> cross_k(e.dec_layers.size());
    std::vector<id<MTLBuffer>> cross_v(e.dec_layers.size());
    for (size_t li = 0; li < e.dec_layers.size(); ++li) {
      cross_k[li] = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.dec_dim * sizeof(float));
      cross_v[li] = alloc_shared(e.dev, static_cast<std::size_t>(T3) * e.dec_dim * sizeof(float));
    }

    // 2. Single-CB full encoder + cross-KV precompute
    id<MTLCommandBuffer> cb_enc = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb_enc computeCommandEncoder];

    // Stage 0: conv2d_in + SiLU
    {
      uint32_t p[7] = {T0, F0, T1, F1, C, bf16_elem(e.conv0_w), bf16_elem(e.conv0_b)};
      [enc setComputePipelineState:g_asr_pso.conv2d_in];
      [enc setBuffer:mel_buf offset:0 atIndex:0];
      [enc setBuffer:e.weights_buf offset:0 atIndex:1];
      [enc setBuffer:s1 offset:0 atIndex:2];
      [enc setBytes:p length:sizeof(p) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(F1, T1, C) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    }
    // Stage 1: dw_conv2 + pw_conv3 + SiLU
    {
      uint32_t p[7] = {T1, F1, T2, F2, C, bf16_elem(e.conv2_w), bf16_elem(e.conv2_b)};
      [enc setComputePipelineState:g_asr_pso.dw_conv2d];
      [enc setBuffer:s1 offset:0 atIndex:0];
      [enc setBuffer:e.weights_buf offset:0 atIndex:1];
      [enc setBuffer:s2a offset:0 atIndex:2];
      [enc setBytes:p length:sizeof(p) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(F2, T2, C) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

      uint32_t pp[5] = {T2, F2, C, bf16_elem(e.conv3_w), bf16_elem(e.conv3_b)};
      [enc setComputePipelineState:g_asr_pso.pw_conv2d_silu];
      [enc setBuffer:s2a offset:0 atIndex:0];
      [enc setBuffer:e.weights_buf offset:0 atIndex:1];
      [enc setBuffer:s2b offset:0 atIndex:2];
      [enc setBytes:pp length:sizeof(pp) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(F2, T2, C) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    }
    // Stage 2: dw_conv5 + pw_conv6 + SiLU
    {
      uint32_t p[7] = {T2, F2, T3, F3, C, bf16_elem(e.conv5_w), bf16_elem(e.conv5_b)};
      [enc setComputePipelineState:g_asr_pso.dw_conv2d];
      [enc setBuffer:s2b offset:0 atIndex:0];
      [enc setBuffer:e.weights_buf offset:0 atIndex:1];
      [enc setBuffer:s3a offset:0 atIndex:2];
      [enc setBytes:p length:sizeof(p) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(F3, T3, C) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];

      uint32_t pp[5] = {T3, F3, C, bf16_elem(e.conv6_w), bf16_elem(e.conv6_b)};
      [enc setComputePipelineState:g_asr_pso.pw_conv2d_silu];
      [enc setBuffer:s3a offset:0 atIndex:0];
      [enc setBuffer:e.weights_buf offset:0 atIndex:1];
      [enc setBuffer:s3b offset:0 atIndex:2];
      [enc setBytes:pp length:sizeof(pp) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(F3, T3, C) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
    }
    // Flatten [256, T3, 16] -> [T3, 4096] -> Linear [T3, 768]
    {
      uint32_t fp[3] = {T3, F3, C};
      [enc setComputePipelineState:g_asr_pso.subsampler_flatten];
      [enc setBuffer:s3b offset:0 atIndex:0];
      [enc setBuffer:flat_buf offset:0 atIndex:1];
      [enc setBytes:fp length:sizeof(fp) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(F3, C, T3) threadsPerThreadgroup:MTLSizeMake(8, 16, 1)];
    }
    enc_linear(enc, e, flat_buf, e.sub_out_w, true, e.sub_out_b, nil, enc_x, T3, e.enc_dim, flat_dim);

    // 24 Macaron Conformer layers
    for (const auto& l : e.enc_layers) {
      // FF1 * 0.5
      enc_rmsnorm(enc, e, enc_x, l.norm_ff1, enc_norm, T3, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.ff1_gate_w, true, l.ff1_gate_b, nil, enc_ff_g, T3, e.enc_ff, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.ff1_up_w, true, l.ff1_up_b, nil, enc_ff_u, T3, e.enc_ff, e.enc_dim);
      enc_swiglu(enc, enc_ff_g, enc_ff_u, enc_ff_g, T3 * e.enc_ff);
      enc_linear(enc, e, enc_ff_g, l.ff1_down_w, true, l.ff1_down_b, enc_x, enc_x, T3, e.enc_dim, e.enc_ff, 0.5f);

      // Bidirectional Self-Attention (QK-norm + RoPE)
      enc_rmsnorm(enc, e, enc_x, l.norm_attn, enc_norm, T3, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.q_w, false, 0, nil, enc_q, T3, e.enc_dim, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.k_w, false, 0, nil, enc_k, T3, e.enc_dim, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.v_w, false, 0, nil, enc_v, T3, e.enc_dim, e.enc_dim);
      enc_head_norm_rope(enc, e, enc_q, l.q_norm, T3, e.enc_heads, e.enc_head_dim, 0, true);
      enc_head_norm_rope(enc, e, enc_k, l.k_norm, T3, e.enc_heads, e.enc_head_dim, 0, true);
      enc_sdpa(enc, enc_q, enc_k, enc_v, enc_attn, T3, T3, e.enc_heads, e.enc_heads, e.enc_head_dim, 0, false);
      enc_linear(enc, e, enc_attn, l.o_w, true, l.o_b, enc_x, enc_x, T3, e.enc_dim, e.enc_dim, 1.0f);

      // Conformer Conv Module: PW1 -> GLU -> DWConv1d -> BN -> SiLU -> PW2
      enc_rmsnorm(enc, e, enc_x, l.norm_conv, enc_norm, T3, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.pw1_w, true, l.pw1_b, nil, enc_conv2, T3, e.enc_dim * 2u, e.enc_dim);
      {
        uint32_t gp[2] = {T3, e.enc_dim};
        [enc setComputePipelineState:g_asr_pso.glu];
        [enc setBuffer:enc_conv2 offset:0 atIndex:0];
        [enc setBuffer:enc_q offset:0 atIndex:1];
        [enc setBytes:gp length:sizeof(gp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(e.enc_dim, T3, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }
      {
        uint32_t dp[9] = {
            T3, e.enc_dim, e.conv_kernel,
            bf16_elem(l.dw_w), bf16_elem(l.dw_b), bf16_elem(l.bn_w),
            bf16_elem(l.bn_b), bf16_elem(l.bn_mean), bf16_elem(l.bn_var)};
        [enc setComputePipelineState:g_asr_pso.dw_conv1d_bn_silu];
        [enc setBuffer:enc_q offset:0 atIndex:0];
        [enc setBuffer:e.weights_buf offset:0 atIndex:1];
        [enc setBuffer:enc_k offset:0 atIndex:2];
        [enc setBytes:dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(e.enc_dim, T3, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }
      enc_linear(enc, e, enc_k, l.pw2_w, true, l.pw2_b, enc_x, enc_x, T3, e.enc_dim, e.enc_dim, 1.0f);

      // FF2 * 0.5
      enc_rmsnorm(enc, e, enc_x, l.norm_ff2, enc_norm, T3, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.ff2_gate_w, true, l.ff2_gate_b, nil, enc_ff_g, T3, e.enc_ff, e.enc_dim);
      enc_linear(enc, e, enc_norm, l.ff2_up_w, true, l.ff2_up_b, nil, enc_ff_u, T3, e.enc_ff, e.enc_dim);
      enc_swiglu(enc, enc_ff_g, enc_ff_u, enc_ff_g, T3 * e.enc_ff);
      enc_linear(enc, e, enc_ff_g, l.ff2_down_w, true, l.ff2_down_b, enc_x, enc_x, T3, e.enc_dim, e.enc_ff, 0.5f);
    }

    // Final encoder norm + encoder_bridge [T3, 768 -> 1024] + precompute cross-KV for all 4 decoder layers
    enc_rmsnorm(enc, e, enc_x, e.enc_final_norm, enc_norm, T3, e.enc_dim);
    enc_linear(enc, e, enc_norm, e.encoder_bridge_w, false, 0, nil, enc_proj, T3, e.dec_dim, e.enc_dim);
    for (size_t li = 0; li < e.dec_layers.size(); ++li) {
      const auto& dl = e.dec_layers[li];
      enc_linear(enc, e, enc_proj, dl.cross_k_w, false, 0, nil, cross_k[li], T3, e.dec_dim, e.dec_dim);
      enc_head_norm_rope(enc, e, cross_k[li], dl.cross_k_norm, T3, e.dec_heads, e.dec_head_dim, 0, false);
      enc_linear(enc, e, enc_proj, dl.cross_v_w, false, 0, nil, cross_v[li], T3, e.dec_dim, e.dec_dim);
    }

    [enc endEncoding];
    [cb_enc commit];
    [cb_enc waitUntilCompleted];
    if ([cb_enc status] != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("oxil-metal asr: encoder command buffer failed");
    }

    // Release heavy subsampler/encoder scratch buffers immediately before decoder loop
    mel_buf = nil; s1 = nil; s2a = nil; s2b = nil; s3a = nil; s3b = nil; flat_buf = nil;
    enc_x = nil; enc_norm = nil; enc_q = nil; enc_k = nil; enc_v = nil;
    enc_attn = nil; enc_ff_g = nil; enc_ff_u = nil; enc_conv2 = nil; enc_proj = nil;

    // 3. Allocate tiny 4-layer decoder self-KV cache + scratch
    const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_seq = prompt_len + max_tokens + 4u;
    const uint32_t kv_dim = e.dec_kv_heads * e.dec_head_dim;
    std::vector<id<MTLBuffer>> self_k(e.dec_layers.size());
    std::vector<id<MTLBuffer>> self_v(e.dec_layers.size());
    for (size_t li = 0; li < e.dec_layers.size(); ++li) {
      self_k[li] = alloc_shared(e.dev, static_cast<std::size_t>(max_seq) * kv_dim * sizeof(float));
      self_v[li] = alloc_shared(e.dev, static_cast<std::size_t>(max_seq) * kv_dim * sizeof(float));
    }

    const uint32_t max_m = std::max<uint32_t>(prompt_len, 1u);
    id<MTLBuffer> ids_buf = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * sizeof(uint32_t));
    id<MTLBuffer> dec_x = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_dim * sizeof(float));
    id<MTLBuffer> dec_norm = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_dim * sizeof(float));
    id<MTLBuffer> dec_q = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_dim * sizeof(float));
    id<MTLBuffer> dec_k = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * kv_dim * sizeof(float));
    id<MTLBuffer> dec_v = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * kv_dim * sizeof(float));
    id<MTLBuffer> dec_attn = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_dim * sizeof(float));
    id<MTLBuffer> dec_ff_g = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_ff * sizeof(float));
    id<MTLBuffer> dec_ff_u = alloc_shared(e.dev, static_cast<std::size_t>(max_m) * e.dec_ff * sizeof(float));
    id<MTLBuffer> logits_buf = alloc_shared(e.dev, static_cast<std::size_t>(e.vocab_size) * sizeof(float));
    id<MTLBuffer> out_id_buf = alloc_shared(e.dev, sizeof(uint32_t));

    // Prefill prompt tokens [prompt_len]
    std::memcpy([ids_buf contents], prompt_ids.data(), static_cast<std::size_t>(prompt_len) * sizeof(uint32_t));
    id<MTLCommandBuffer> cb_pre = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> pre_enc = [cb_pre computeCommandEncoder];
    run_decoder_pass(pre_enc, e, ids_buf, prompt_len, 0u, T3,
                     dec_x, dec_norm, dec_q, dec_k, dec_v, dec_attn, dec_ff_g, dec_ff_u,
                     self_k, self_v, cross_k, cross_v, logits_buf, out_id_buf);
    [pre_enc endEncoding];
    [cb_pre commit];
    [cb_pre waitUntilCompleted];
    if ([cb_pre status] != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("oxil-metal asr: decoder prefill failed");
    }

    rust::Vec<uint32_t> generated;
    uint32_t next_tok = *reinterpret_cast<const uint32_t*>([out_id_buf contents]);
    uint32_t pos = prompt_len;
    for (uint32_t step = 0; step < max_tokens; ++step) {
      if (next_tok == e.eos_token_id || next_tok == e.nospeech_token_id) {
        break;
      }
      generated.push_back(next_tok);
      if (step + 1u >= max_tokens) break;

      *reinterpret_cast<uint32_t*>([ids_buf contents]) = next_tok;
      id<MTLCommandBuffer> cb = [e.queue commandBuffer];
      id<MTLComputeCommandEncoder> denc = [cb computeCommandEncoder];
      run_decoder_pass(denc, e, ids_buf, 1u, pos, T3,
                       dec_x, dec_norm, dec_q, dec_k, dec_v, dec_attn, dec_ff_g, dec_ff_u,
                       self_k, self_v, cross_k, cross_v, logits_buf, out_id_buf);
      [denc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("oxil-metal asr: decoder step failed");
      }
      next_tok = *reinterpret_cast<const uint32_t*>([out_id_buf contents]);
      ++pos;
    }

    return generated;
  }
}

void cohere_asr_destroy(uint64_t handle) {
  try {
    std::lock_guard<std::mutex> lk(asr_mu());
    asr_engines().erase(handle);
  } catch (...) {}
}

} // namespace oxil::metal
