#import "oxil_ane.hpp"
#include <dlfcn.h>
#include <stdexcept>

// Dynamically resolved, benchmark only. No private framework at link time.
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

void AneProjection::open() {
  static void* library = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LOCAL | RTLD_NOW);
  if (!library) throw std::runtime_error("ANE: framework unavailable");
  @try {
    NSString* mil = [NSString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremltools-version\", \"8.0\"}})]\n{\n"
         "  func main<ios18>(tensor<fp16, [1,1,%u,%u]> x, tensor<fp16, [1,1,%u,%u]> w) {\n"
         "    bool no = const()[name = string(\"no\"), val = bool(false)];\n"
         "    bool yes = const()[name = string(\"yes\"), val = bool(true)];\n"
         "    tensor<fp16, [1,1,%u,%u]> y = matmul(transpose_x = no, transpose_y = yes, x = x, y = w)[name = string(\"y\")];\n"
         "  } -> (y);\n}\n", rows, hidden, channels, hidden, rows, channels];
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
    auto check = [](NSDictionary* port, unsigned h, unsigned width) {
      if (![port[@"Type"] isEqual:@"Float16"] || [port[@"Height"] unsignedIntValue] != h ||
          [port[@"Width"] unsignedIntValue] != width || [port[@"RowStride"] unsignedIntValue] != width * 2 ||
          [port[@"BatchStride"] unsignedIntValue] != h * width * 2)
        throw std::runtime_error("ANE: unsupported surface layout");
    };
    NSArray* in = net[@"LiveInputList"];
    if (in.count != 2 || [net[@"LiveOutputList"] count] != 1)
      throw std::runtime_error("ANE: unexpected port count");
    for (NSDictionary* port in in) check(port, [port[@"Name"] isEqual:@"w"] ? channels : rows, hidden);
    check([net[@"LiveOutputList"] firstObject], rows, channels);
    x = surface(rows * hidden * 2);
    w = surface(channels * hidden * 2);
    y = surface(rows * channels * 2);
    const bool weights_first = [inputs.firstObject isEqual:@"w"];
    request = [req requestWithInputs:@[[io objectWithIOSurface:weights_first ? w : x],
                                       [io objectWithIOSurface:weights_first ? x : w]]
                        inputIndices:@[@0,@1] outputs:@[[io objectWithIOSurface:y]]
                       outputIndices:@[@0] procedureIndex:@0];
    if (!request) throw std::runtime_error("ANE: cannot create request");
  } @catch (NSException* e) {
    throw std::runtime_error(e.reason.UTF8String);
  }
}

bool AneProjection::evaluate() {
  @try {
    NSError* error = nil;
    if ([model evaluateWithQoS:qos options:@{} request:request error:&error]) return true;
    NSLog(@"ANE evaluation: %@", error);
  } @catch (NSException* e) { NSLog(@"ANE evaluation: %@", e.reason); }
  return false;
}

AneProjection::~AneProjection() {
  @try {
    if (loaded) [model unloadWithQoS:qos error:nullptr];
  } @catch (NSException* e) { NSLog(@"ANE unload: %@", e.reason); }
  request = nil;
  if (x) CFRelease(x);
  if (w) CFRelease(w);
  if (y) CFRelease(y);
}
} // namespace oxil::metal
