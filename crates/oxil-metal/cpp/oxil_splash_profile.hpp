#pragma once

#include "oxil_univ_runtime.hpp"
#include <cmath>
#include <optional>

namespace oxil::metal {
struct SplashProfile {
  unsigned channels;
  double gpu, hybrid, kl;
  bool greedy;

  bool acceptable() const {
    return (channels == 4096 || channels == 6144) && greedy &&
           std::isfinite(kl) && std::abs(kl) <= 1e-6 &&
           std::isfinite(gpu) && hybrid > 0 && hybrid < gpu;
  }
};

NSString* splash_path(const UnivEngineImpl&, const UnivInitDesc&, const std::string& cache);
std::optional<SplashProfile> load_splash(NSString* path);
void save_splash(NSString* path, const SplashProfile& profile);
} // namespace oxil::metal
