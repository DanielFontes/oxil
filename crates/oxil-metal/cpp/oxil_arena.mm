#import "oxil_arena.hpp"
#import "oxil_context.hpp"

#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

constexpr std::uint64_t align_up(std::uint64_t v, std::uint64_t align) noexcept {
  return (v + align - 1ULL) & ~(align - 1ULL);
}

}  // namespace

OxilArena::OxilArena(
    id<MTLDevice> device, std::uint64_t private_bytes, std::uint64_t shared_bytes)
    : private_bytes_(align_up(private_bytes, 4096ULL)),
      shared_bytes_(align_up(shared_bytes, 4096ULL)) {
  if (!device) {
    throw std::runtime_error("oxil-metal: OxilArena requires a valid MTLDevice");
  }
  if (private_bytes_ > 0) {
    private_buf_ = [device newBufferWithLength:private_bytes_
                                       options:MTLResourceStorageModePrivate];
    if (!private_buf_) {
      throw std::runtime_error("oxil-metal: failed to allocate private scratch arena");
    }
    private_buf_.label = @"oxil.metal.scratch_arena";
  }
  if (shared_bytes_ > 0) {
    shared_buf_ = [device newBufferWithLength:shared_bytes_
                                      options:MTLResourceStorageModeShared];
    if (!shared_buf_) {
      throw std::runtime_error("oxil-metal: failed to allocate shared I/O arena");
    }
    shared_buf_.label = @"oxil.metal.shared_io";
  }
}

BufRef OxilArena::alloc_scratch(std::uint64_t nbytes) {
  const std::uint64_t aligned = align_up(nbytes, 256ULL);
  if (scratch_cursor_ + aligned > private_bytes_) {
    throw std::runtime_error(
        "oxil-metal: private scratch arena overflow (cursor=" +
        std::to_string(scratch_cursor_) + ", req=" + std::to_string(aligned) +
        ", cap=" + std::to_string(private_bytes_) + ")");
  }
  BufRef ref = wrap(private_buf_, scratch_cursor_, nbytes);
  scratch_cursor_ += aligned;
  return ref;
}

void* OxilArena::shared_ptr(std::uint64_t byte_offset) const noexcept {
  if (!shared_buf_ || byte_offset >= shared_bytes_) return nullptr;
  return static_cast<std::uint8_t*>(shared_buf_.contents) + byte_offset;
}

BufRef OxilArena::shared_ref(std::uint64_t byte_offset, std::uint64_t nbytes) const noexcept {
  return wrap(shared_buf_, byte_offset, nbytes);
}

BufRef OxilArena::wrap(id<MTLBuffer> buf, std::uint64_t offset, std::uint64_t nbytes) noexcept {
  return BufRef{
      .mtl_buf = reinterpret_cast<std::uint64_t>((__bridge void*)buf),
      .offset = offset,
      .nbytes = nbytes,
  };
}

id<MTLBuffer> OxilArena::unwrap(const BufRef& ref) noexcept {
  if (ref.mtl_buf == 0) return nil;
  return (__bridge id<MTLBuffer>)reinterpret_cast<void*>(ref.mtl_buf);
}

}  // namespace oxil::metal
