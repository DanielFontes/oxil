// Standalone Metal parity check; no checkpoint or server required.
#import <Metal/Metal.h>
#include "../crates/oxil-metal/cpp/shaders/univ_fusion.hpp"
#include "../crates/oxil-metal/cpp/shaders/univ_ops.hpp"
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>

using namespace oxil::metal;
using Buffer = id<MTLBuffer>;

static id<MTLLibrary> compile(id<MTLDevice> dev, const std::string& src, bool bf) {
  auto opts = [MTLCompileOptions new];
  opts.languageVersion = bf ? MTLLanguageVersion3_2 : MTLLanguageVersion3_1;
  NSError* err = nil;
  auto lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
  if (!lib) { NSLog(@"%@", err); std::exit(1); }
  return lib;
}

int main() {
  @autoreleasepool {
    auto dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    auto queue = [dev newCommandQueue];
    auto buffer = [&](unsigned bytes) {
      return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    const bool native = [dev supportsFamily:MTLGPUFamilyApple9];
    for (bool bf : {false, true}) {
      auto ops = compile(dev, build_univ_ops_source(bf), bf);
      for (unsigned bits : {4u, 6u, 8u}) for (unsigned gs : {32u, 64u, 128u})
      for (bool glu : {false, true}) @autoreleasepool {
        const unsigned m = bf ? 13 : 7, n = 128, k = 512;
        auto lib = compile(dev, build_univ_fusion_source(false, bf, glu, bf ? 16 : 8, gs, bits), bf);
        if (bf && !native) continue;
        std::mt19937 rng(123);
        Buffer x = buffer(m*k*2), scale = buffer(m*4), result = buffer(m*n*2);
        Buffer w[2], s[2], b[2], ref[2], out[2];
        for (unsigned i = 0; i < m*k; ++i) {
          float v = (int(rng()%17)-8) / 16.f;
          static_cast<uint16_t*>(x.contents)[i] = bf ? std::bit_cast<uint32_t>(v) >> 16
                                                     : std::bit_cast<uint16_t>(__fp16(v));
        }
        std::fill_n(static_cast<float*>(scale.contents), m, 1.f / 64);
        unsigned p[4][12]{};
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        auto pipeline = [&](id<MTLLibrary> src, NSString* name) {
          NSError* err = nil;
          auto ps = [dev newComputePipelineStateWithFunction:[src newFunctionWithName:name] error:&err];
          if (!ps) { NSLog(@"%@", err); std::exit(1); }
          [enc setComputePipelineState:ps];
        };
        auto bind = [&](Buffer buf, unsigned idx) { [enc setBuffer:buf offset:0 atIndex:idx]; };
        pipeline(lib, @"oxil_qgemm_q4_m32_2x4");
        for (unsigned j = 0; j < 2; ++j) {
          w[j] = buffer(n*k*bits/8);
          s[j] = buffer(n*k/gs*2);
          b[j] = buffer(n*k/gs*2);
          ref[j] = buffer(m*n*2);
          out[j] = buffer(m*n*2);
          for (unsigned i = 0; i < w[j].length; ++i) static_cast<uint8_t*>(w[j].contents)[i] = rng();
          for (unsigned i = 0; i < n*k/gs; ++i) {
            static_cast<__fp16*>(s[j].contents)[i] = (1 + rng()%3) / float(8u << bits);
            static_cast<__fp16*>(b[j].contents)[i] = -0.125f;
          }
          unsigned params[12]{m,n,k,gs,bits,0,0,2};
          std::memcpy(p[j], params, sizeof(params));
          bind(x,0); bind(scale,1); bind(w[j],2); bind(s[j],3); bind(b[j],4); bind(ref[j],5);
          [enc setBytes:p[j] length:sizeof(params) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1,n/64,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        if (glu) {
          pipeline(ops, @"univ_gated_elem");
          bind(ref[0],0); bind(ref[1],1); bind(result,2); bind(x,3); bind(scale,4);
          unsigned ep[]{m,n,1,0};
          [enc setBytes:ep length:sizeof(ep) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(1,m,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        pipeline(lib, @"univ_fused_affine");
        bind(x,0); bind(scale,1);
        [enc setBytes:p length:sizeof(p) atIndex:2];
        for (unsigned j = 0; j < 4; ++j) {
          bind(w[j%2],3+j*4); bind(s[j%2],4+j*4); bind(b[j%2],5+j*4); bind(out[j%2],6+j*4);
        }
        [enc dispatchThreadgroups:MTLSizeMake(1,n/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) { NSLog(@"%@", cmd.error); return 1; }
        for (unsigned j = 0; j < (glu ? 1u : 2u); ++j) {
          auto expected = glu ? result : ref[j];
          if (std::memcmp(expected.contents, out[j].contents, m*n*2)) {
            std::fprintf(stderr, "Mismatch Q%u gs=%u M=%u glu=%d output=%u\n", bits, gs, m, glu, j);
            return 1;
          }
        }
      }
      std::printf("Metal %s Q4/Q6/Q8: %s\n", bf ? "3.2" : "3.1",
                  bf && !native ? "compiled only" : "BF16 outputs match unfused kernels");
    }
  }
}
