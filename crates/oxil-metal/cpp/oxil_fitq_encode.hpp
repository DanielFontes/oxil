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

}  // namespace oxil::metal
