#pragma once

#include "oxil_types.hpp"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

#ifdef __OBJC__

// Static pre-allocated private scratch arena + shared CPU/GPU tiny I/O buffer.
// Eliminates all per-step Metal buffer allocations during hot decode.
class OxilArena {
 public:
  OxilArena(id<MTLDevice> device, std::uint64_t private_bytes, std::uint64_t shared_bytes);

  id<MTLBuffer> private_buf() const noexcept { return private_buf_; }
  id<MTLBuffer> shared_buf() const noexcept { return shared_buf_; }
  std::uint64_t private_capacity() const noexcept { return private_bytes_; }
  std::uint64_t shared_capacity() const noexcept { return shared_bytes_; }

  // 256-byte aligned bump allocation out of the private scratch buffer (reset per step).
  void reset_scratch() noexcept { scratch_cursor_ = 0; }
  BufRef alloc_scratch(std::uint64_t nbytes);

  // Raw CPU pointer into the shared I/O buffer at `byte_offset`.
  void* shared_ptr(std::uint64_t byte_offset = 0) const noexcept;
  BufRef shared_ref(std::uint64_t byte_offset, std::uint64_t nbytes) const noexcept;

  static BufRef wrap(id<MTLBuffer> buf, std::uint64_t offset, std::uint64_t nbytes) noexcept;
  static id<MTLBuffer> unwrap(const BufRef& ref) noexcept;

 private:
  id<MTLBuffer> private_buf_ = nil;
  id<MTLBuffer> shared_buf_ = nil;
  std::uint64_t private_bytes_ = 0;
  std::uint64_t shared_bytes_ = 0;
  std::uint64_t scratch_cursor_ = 0;
};

#endif

}  // namespace oxil::metal
