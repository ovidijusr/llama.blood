// Compare split verification with the single-simdgroup streaming reference.
// Run from the repository root on Apple Silicon.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

enum {
  Cap = 2112,
  Width = 16,
  Heads = 32,
  Dim = 128,
  Elements = Width * Heads * Dim
};
typedef struct {
  uint32_t prefix, cap, tail, stride, prefixParts, parts;
  float scale;
  uint32_t pos;
} Attention;

static float sample(uint32_t *state) {
  *state = 1664525u * *state + 1013904223u;
  return ((int)(*state >> 23) - 256) / 128.f;
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d)
      return 1;
    id<MTLCommandQueue> queue = [d newCommandQueue];
    NSError *err = nil;
    NSMutableString *src = [NSMutableString string];
    for (NSString *name in @[ @"common", @"ops" ]) {
      NSString *file =
          [NSString stringWithFormat:@"src/kernels/%@.metal", name];
      NSString *s = [NSString stringWithContentsOfFile:file
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
      if (!s) {
        NSLog(@"%@", err);
        return 1;
      }
      [src appendString:s];
    }
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 1;
    }
    id<MTLComputePipelineState> ps[2];
    for (int i = 0; i < 2; ++i) {
      id<MTLFunction> fn =
          [lib newFunctionWithName:i ? @"muse_verify" : @"muse_attention"];
      ps[i] = [d newComputePipelineStateWithFunction:fn error:&err];
      if (!ps[i]) {
        NSLog(@"%@", err);
        return 1;
      }
    }
    uint32_t state = 42;
    id<MTLBuffer> data[8], out[2];
    for (int i = 0; i < 7; ++i) {
      bool kv = i == 1 || i == 2;
      unsigned count = kv ? Cap * 2 * Dim : (i == 0 || i == 6 ? Elements : 4);
      data[i] = [d newBufferWithLength:count * (kv ? 2 : 4)
                               options:MTLResourceStorageModeShared];
      for (unsigned j = 0; j < count; ++j) {
        if (kv)
          ((__fp16 *)data[i].contents)[j] = sample(&state);
        else
          ((float *)data[i].contents)[j] = sample(&state);
      }
    }
    for (int i = 0; i < 2; ++i)
      out[i] = [d newBufferWithLength:Elements * sizeof(float)
                              options:MTLResourceStorageModeShared];
    float maxError = 0;
    unsigned cases = 0;
    for (unsigned width = 8; width <= 16; width *= 2)
      for (unsigned tree = 0; tree <= width; tree += width)
        for (NSNumber *length in @[ @0, @13, @16, @17, @257, @2047, @2071 ])
          for (NSNumber *limit in @[ @0, @2048 ]) {
            unsigned n = length.unsignedIntValue,
                     window = limit.unsignedIntValue;
            Attention a = {n + width, Cap, 0, 0, 0, 0, 1.f / sqrtf(Dim), n};
            uint32_t positions[Width * 2] = {0};
            for (unsigned j = 0; j < width; ++j) {
              unsigned parent = (j - 1) / 2;
              positions[j] = j ? positions[parent] + 1 : n;
              positions[width + j] =
                  (1u << j) | (j ? positions[width + parent] : 0);
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (unsigned i = 0; i < 2; ++i) {
              memset(out[i].contents, 0xff, out[i].length);
              [e setComputePipelineState:ps[i]];
              data[7] = out[i];
              for (unsigned j = 0; j < 8; ++j)
                [e setBuffer:data[j] offset:0 atIndex:j];
              [e setBytes:&a length:sizeof a atIndex:8];
              [e setBytes:&window length:sizeof window atIndex:9];
              [e setBytes:positions length:sizeof positions atIndex:10];
              [e setBytes:&tree length:sizeof tree atIndex:11];
              [e dispatchThreadgroups:MTLSizeMake(Heads, width, 1)
                  threadsPerThreadgroup:MTLSizeMake(i ? 128 : 32, 1, 1)];
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
              NSLog(@"%@", cb.error);
              return 1;
            }
            for (unsigned j = 0; j < width * Heads * Dim; ++j) {
              float error = fabsf(((float *)out[0].contents)[j] -
                                  ((float *)out[1].contents)[j]);
              if (!(error < 2e-5f)) {
                fprintf(stderr,
                        "width=%u tree=%u pos=%u window=%u index=%u error=%g\n",
                        width, tree, n, window, j, error);
                return 1;
              }
              maxError = fmaxf(error, maxError);
            }
            ++cases;
          }
    printf("PASS %u verification cases, max absolute error %g\n", cases,
           maxError);
  }
}
