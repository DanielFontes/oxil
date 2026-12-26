#import "oxil_ane.hpp"
#include <dlfcn.h>
#include <stdexcept>

// Dynamically resolved only on opt-in. No private framework at link time.
@protocol OxilAneApi
+ (id)modelWithMILText:(NSData*)text weights:(id)weights optionsPlist:(id)options;
+ (id)inMemoryModelWithDescriptor:(id)desc;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray*)inputs inputIndices:(NSArray*)ids outputs:(NSArray*)outputs
          outputIndices:(NSArray*)outIds procedureIndex:(NSNumber*)index;
- (BOOL)compileWithQoS:(unsigned)qos options:(NSDictionary*)opts error:(NSError**)error;
- (NSString*)hexStringIdentifier;
- (BOOL)loadWithQoS:(unsigned)qos options:(NSDictionary*)opts error:(NSError**)error;
- (BOOL)unloadWithQoS:(unsigned)qos error:(NSError**)error;
- (BOOL)evaluateWithQoS:(unsigned)qos options:(NSDictionary*)opts request:(id)req error:(NSError**)error;
@end

namespace oxil::metal {
namespace {
constexpr unsigned qos = 21;
IOSurfaceRef surface(unsigned bytes) {
  auto s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
    (id)kIOSurfaceWidth: @(bytes), (id)kIOSurfaceHeight: @1,
    (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(bytes),
    (id)kIOSurfaceAllocSize: @(bytes)
  });
  if (!s) throw std::runtime_error("ANE: IOSurface allocation failed");
  return s;
}
}

void AneProjection::open(unsigned k, unsigned n, bool int8) {
  static void* library = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LOCAL | RTLD_NOW);
  if (!library) throw std::runtime_error("ANE: framework unavailable");
  @try {
    NSString* type = int8 ? @"int8" : @"fp16";
    NSString* convert = int8 ? [NSString stringWithFormat:
        @"    tensor<fp16, [1,1,%u,%u]> xd = dequantize(input = x, scale = fp16(0.0625));\n"
         "    tensor<fp16, [1,1,%u,%u]> wd = dequantize(input = w, scale = fp16(0.0625));\n",
         rows, k, n, k] : @"";
    NSString* mil = [NSString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"8.0\"}})]\n{\n"
         "  func main<ios18>(tensor<%@, [1,1,%u,%u]> x, tensor<%@, [1,1,%u,%u]> w) {\n%@"
         "    bool no = const()[name = string(\"no\"), val = bool(false)];\n"
         "    bool yes = const()[name = string(\"yes\"), val = bool(true)];\n"
         "    tensor<fp16, [1,1,%u,%u]> y = matmul(transpose_x = no, transpose_y = yes, x = %@, y = %@)[name = string(\"y\")];\n"
         "  } -> (y);\n}\n", type, rows, k, type, n, k, convert, rows, n,
         int8 ? @"xd" : @"x", int8 ? @"wd" : @"w"];
    Class<OxilAneApi> desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class<OxilAneApi> mem = NSClassFromString(@"_ANEInMemoryModel");
    Class<OxilAneApi> io = NSClassFromString(@"_ANEIOSurfaceObject");
    Class<OxilAneApi> req = NSClassFromString(@"_ANERequest");
    id d = [desc modelWithMILText:[mil dataUsingEncoding:NSUTF8StringEncoding] weights:@{} optionsPlist:nil];
    if (!d) throw std::runtime_error("ANE: missing descriptor");
    model = [mem inMemoryModelWithDescriptor:d];
    NSError* error = nil;
    NSString* identifier = [model hexStringIdentifier];
    if (!identifier.length || [identifier rangeOfCharacterFromSet:
        [NSCharacterSet characterSetWithCharactersInString:@"0123456789ABCDEFabcdef_"].invertedSet].location != NSNotFound)
      throw std::runtime_error("ANE: invalid model identifier");
    NSString* dir = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
    if (![[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&error] ||
        ![mil writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES encoding:NSUTF8StringEncoding error:&error])
      throw std::runtime_error("ANE: cannot stage MIL");
    if (![model compileWithQoS:qos options:@{} error:&error] ||
        ![model loadWithQoS:qos options:@{} error:&error]) {
      NSLog(@"ANE compile/load: %@", error);
      throw std::runtime_error("ANE: cannot load matmul");
    }
    loaded = true;
    NSDictionary* attrs = [model valueForKey:@"modelAttributes"];
    NSArray* inputs = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
    if (inputs.count != 2 || ![inputs containsObject:@"w"] || ![inputs containsObject:@"x"])
      throw std::runtime_error("ANE: unexpected input layout");
    // The compiler can change surface order and stride across OS versions.
    NSDictionary* net = [attrs[@"NetworkStatusList"] firstObject];
    auto check = [](NSDictionary* port, unsigned h, unsigned width, unsigned size) {
      if (![port[@"Type"] isEqual:(size == 1 ? @"Int8" : @"Float16")] || [port[@"Height"] unsignedIntValue] != h ||
          [port[@"Width"] unsignedIntValue] != width || [port[@"RowStride"] unsignedIntValue] != width * size ||
          [port[@"BatchStride"] unsignedIntValue] != h * width * size)
        throw std::runtime_error("ANE: unsupported surface layout");
    };
    NSArray* in = net[@"LiveInputList"];
    if (in.count != 2 || [net[@"LiveOutputList"] count] != 1)
      throw std::runtime_error("ANE: unexpected port count");
    const unsigned size = int8 ? 1 : 2;
    for (unsigned i = 0; i < 2; ++i) {
      if (![in[i][@"Name"] isEqual:inputs[i]]) throw std::runtime_error("ANE: invalid port order");
      check(in[i], [inputs[i] isEqual:@"w"] ? n : rows, k, size);
    }
    check([net[@"LiveOutputList"] firstObject], rows, n, 2);
    x = surface(rows * k * size);
    w = surface(n * k * size);
    y = surface(rows * n * 2);
    const bool weights_first = [inputs.firstObject isEqual:@"w"];
    auto bind = [&](IOSurfaceRef weight) {
      return [req requestWithInputs:@[[io objectWithIOSurface:weights_first ? weight : x],
                                       [io objectWithIOSurface:weights_first ? x : weight]]
                        inputIndices:@[@0,@1] outputs:@[[io objectWithIOSurface:y]]
                       outputIndices:@[@0] procedureIndex:@0];
    };
    request = bind(w);
    if (int8) {
      alternate = surface(n * k);
      second = bind(alternate);
    }
    if (!request || (int8 && !second)) throw std::runtime_error("ANE: cannot create request");
  } @catch (NSException* e) {
    throw std::runtime_error(e.reason.UTF8String);
  }
}

bool AneProjection::evaluate(bool odd) {
  @try {
    NSError* error = nil;
    if ([model evaluateWithQoS:qos options:@{} request:(odd ? second : request) error:&error]) return true;
    NSLog(@"ANE evaluation: %@", error);
  } @catch (NSException* e) { NSLog(@"ANE evaluation: %@", e.reason); }
  return false;
}

AneProjection::~AneProjection() {
  @try {
    if (loaded) [model unloadWithQoS:qos error:nullptr];
  } @catch (NSException* e) { NSLog(@"ANE unload: %@", e.reason); }
  request = nil;
  second = nil;
  if (alternate) CFRelease(alternate);
  if (x) CFRelease(x);
  if (w) CFRelease(w);
  if (y) CFRelease(y);
}
} // namespace oxil::metal
