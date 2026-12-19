#pragma once

#include "rust/cxx.h"
#include <cstdint>

namespace oxil::metal {

void oxil_metal_fitq_encode_tiles(
    std::uint32_t code_id,
    std::uint32_t effort_id,
    rust::Slice<const float> targets,
    rust::Slice<const float> weights,
    rust::Slice<std::uint32_t> out_words);

void oxil_blas_sgemm_f32(
    bool trans_a,
    bool trans_b,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    float alpha,
    rust::Slice<const float> a,
    std::uint32_t lda,
    rust::Slice<const float> b,
    std::uint32_t ldb,
    float beta,
    rust::Slice<float> c,
    std::uint32_t ldc);

}  // namespace oxil::metal
