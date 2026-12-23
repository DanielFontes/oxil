#pragma once

#include "oxil_univ_runtime.hpp"
#include <initializer_list>

namespace oxil::metal {
bool can_join_draft_kv(const UnivEngineImpl& eng, unsigned count, unsigned width);
void encode_joined_kv(UnivEngineImpl& eng, UnivSessionSlot& slot, const UnivJoinedKv& joined,
                      unsigned layer, unsigned width, float rope_step);

struct UnivProjection {
  const UnivGpuLinear& linear;
  const BufRef& output;
};

void encode_univ_group(UnivEngineImpl& eng, const BufRef& input, std::uint32_t m,
    const BufRef* px, const BufRef* pu, std::initializer_list<UnivProjection> projections);

bool encode_univ_swiglu(UnivEngineImpl& eng, const BufRef& input, std::uint32_t m,
    const BufRef* px, const BufRef* pu, const UnivGpuLinear& gate, const UnivGpuLinear& up,
    const BufRef& output);
}  // namespace oxil::metal
