#pragma once

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

namespace oxil::metal {

// Dynamic matmul. Each layer supplies its weights as data so a
// single program suffices for the whole stack. No model weights go to disk.
struct AneProjection {
  static constexpr unsigned rows = 512, hidden = 6656, channels = 4096;
  IOSurfaceRef x = nullptr, w = nullptr, y = nullptr, alternate = nullptr;
  id model = nil, request = nil, second = nil;
  bool loaded = false;
  AneProjection() = default;
  AneProjection(const AneProjection&) = delete;
  AneProjection& operator=(const AneProjection&) = delete;
  ~AneProjection();
  void open(unsigned k = hidden, unsigned n = channels, bool int8 = false);
  bool evaluate(bool odd = false);
};

} // namespace oxil::metal
