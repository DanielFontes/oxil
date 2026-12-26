#pragma once

#include "oxil_univ_runtime.hpp"
#include <cmath>
#include <optional>

namespace oxil::metal {
struct SplashError {
  double ane = 0, ffn = 0;

  bool acceptable() const {
    return ane >= 0 && ane <= 0.10 && ffn >= 0 && ffn <= 0.05;
  }

  void include(double difference, double contribution, double full) {
    if (!std::isfinite(difference) || !std::isfinite(contribution) || !std::isfinite(full) ||
        difference < 0 || contribution <= 0 || full <= 0) {
      ane = ffn = INFINITY;
      return;
    }
    ane = std::max(ane, std::sqrt(difference / contribution));
    ffn = std::max(ffn, std::sqrt(difference / full));
  }
};

struct SplashProfile {
  unsigned channels;
  double gpu, hybrid;
  SplashError error;

  bool acceptable() const {
    return (channels == 4096 || channels == 6144) && error.acceptable() &&
           std::isfinite(gpu) && hybrid > 0 && hybrid < gpu;
  }
};

NSString* splash_path(const UnivEngineImpl&, const UnivInitDesc&, const std::string& cache);
std::optional<SplashProfile> load_splash(NSString* path);
void save_splash(NSString* path, const SplashProfile& profile);
} // namespace oxil::metal
