#include "oxil_splash_profile.hpp"
#include "oxil-metal/src/ffi_univ.rs.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>

namespace oxil::metal {
namespace {
NSString* digest(NSData* data) {
  unsigned char hash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, static_cast<CC_LONG>(data.length), hash);
  NSMutableString* text = [NSMutableString string];
  for (auto byte : hash) [text appendFormat:@"%02x", byte];
  return text;
}

// Avoid reading tens of GB of mapped weights at every startup. ctime also
// changes when a file is replaced with the original mtime preserved.
bool stamp(NSMutableArray* key, NSString* path) {
  struct stat st{};
  if (!path || stat(path.fileSystemRepresentation, &st) || !S_ISREG(st.st_mode)) return false;
  [key addObject:@[path, @(st.st_dev), @(st.st_ino), @(st.st_size),
                   @(st.st_mtimespec.tv_sec), @(st.st_mtimespec.tv_nsec),
                   @(st.st_ctimespec.tv_sec), @(st.st_ctimespec.tv_nsec)]];
  return true;
}
} // namespace

NSString* splash_path(const UnivEngineImpl& engine, const UnivInitDesc& desc, const std::string& cache) {
  if (cache.empty()) return nil;
  const auto& caps = OxilContext::instance().caps();
  auto process = NSProcessInfo.processInfo;
  NSMutableArray* key = [NSMutableArray arrayWithArray:@[
    @"splash-rms-v3", @(engine.stream->using_metal4()), process.operatingSystemVersionString, @(process.physicalMemory),
    @(caps.device_name.c_str()), @(caps.gpu_cores), @(engine.kv_mode), @(engine.use_gelu_tanh)
  ]];
  // The executable contains both the Metal sources and the ANE MIL generator.
  if (!stamp(key, NSBundle.mainBundle.executablePath)) return nil;
  NSMutableSet* dirs = [NSMutableSet set];
  for (const auto& shard : desc.shard_paths) {
    NSString* path = [[NSString alloc] initWithBytes:shard.data() length:shard.size()
                                            encoding:NSUTF8StringEncoding];
    if (!stamp(key, path)) return nil;
    NSString* dir = path.stringByDeletingLastPathComponent;
    if (![dirs containsObject:dir]) {
      if (!stamp(key, [dir stringByAppendingPathComponent:@"config.json"])) return nil;
      [dirs addObject:dir];
    }
  }
  for (const auto& l : engine.layers) {
    for (const auto* w : {&l.gate_proj, &l.up_proj, &l.down_proj})
      [key addObject:@[@(w->bits), @(w->gs), @(w->is_f16)]];
  }
  NSData* bytes = [NSJSONSerialization dataWithJSONObject:key options:0 error:nil];
  if (!bytes) return nil;
  NSString* dir = [@(cache.c_str()) stringByAppendingPathComponent:@"splash-m1"];
  return [dir stringByAppendingPathComponent:[digest(bytes) stringByAppendingString:@".plist"]];
}

std::optional<SplashProfile> load_splash(NSString* path, bool metal4) {
  if (!path) return {};
  struct stat st{};
  if (lstat(path.fileSystemRepresentation, &st) || !S_ISREG(st.st_mode) || st.st_size > 4096) return {};
  NSDictionary* d = [NSDictionary dictionaryWithContentsOfURL:[NSURL fileURLWithPath:path] error:nil];
  if (![d[@"key"] isEqual:path.lastPathComponent]) return {};
  for (NSString* field in @[@"channels", @"gpu", @"hybrid", @"aneRms", @"ffnRms", @"kl", @"greedy"])
    if (![d[field] isKindOfClass:NSNumber.class]) return {};
  SplashProfile p{[d[@"channels"] unsignedIntValue], [d[@"gpu"] doubleValue],
                  [d[@"hybrid"] doubleValue], {[d[@"aneRms"] doubleValue], [d[@"ffnRms"] doubleValue]},
                  [d[@"kl"] doubleValue], [d[@"greedy"] boolValue]};
  if (metal4 && p.channels && !p.parity()) return {};
  if (p.channels ? !p.acceptable() : (p.error.ane != 0 || p.error.ffn != 0 ||
      !std::isfinite(p.gpu) || p.gpu <= 0 || p.gpu != p.hybrid))
    return {};
  return p;
}

void save_splash(NSString* path, const SplashProfile& p) {
  if (!path) return;
  NSDictionary* d = @{@"key": path.lastPathComponent, @"channels": @(p.channels),
                      @"gpu": @(p.gpu), @"hybrid": @(p.hybrid),
                      @"aneRms": @(p.error.ane), @"ffnRms": @(p.error.ffn),
                      @"kl": @(p.kl), @"greedy": @(p.greedy)};
  if (![NSFileManager.defaultManager createDirectoryAtPath:path.stringByDeletingLastPathComponent
                              withIntermediateDirectories:YES attributes:nil error:nil] ||
      ![d writeToFile:path atomically:YES])
    std::fprintf(stderr, "Splash: unable to save calibration profile\n");
}
} // namespace oxil::metal
