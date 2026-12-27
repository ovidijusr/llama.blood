// Exercise both quantized formats and partially populated M5 prompt tiles.
// Binary fractions make both inputs and every intermediate sum exact.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static void scale(unsigned char *dst, float f) {
  __fp16 h = f;
  memcpy(dst, &h, 2);
}

static float coefficient(const unsigned char *row, unsigned bits, unsigned k) {
  if (bits == 8)
    return (int8_t)row[34 * (k / 32) + 2 + k % 32] / 64.f;
  const unsigned char *b = row + 210 * (k / 256);
  int h = (k / 128) % 2, i = (k / 32) % 4, j = k % 32;
  int lo = b[64 * h + 32 * (i % 2) + j] >> (i < 2 ? 0 : 4);
  int hi = b[128 + 32 * h + j] >> (2 * i);
  return (((lo & 15) + 16 * (hi & 3)) - 32) * (int8_t)b[192 + (k / 16) % 16] /
         512.f;
}

int main(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (![device supportsFamily:MTLGPUFamilyApple10])
      return 77;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSMutableString *source = [NSMutableString string];
    NSError *err = nil;
    for (NSString *file in
         @[ @"common", @"matmul_dec", @"matmul_pre", @"muse_m5" ]) {
      NSString *path =
          [NSString stringWithFormat:@"src/kernels/%@.metal", file];
      NSString *contents =
          [NSString stringWithContentsOfFile:path
                                    encoding:NSUTF8StringEncoding
                                       error:&err];
      if (!contents) {
        NSLog(@"%@", err);
        return 1;
      }
      [source appendString:contents];
    }
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [device newLibraryWithSource:source
                                              options:options
                                                error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 1;
    }
    enum { K = 512, N = 128, M = 512 };
    id<MTLBuffer> x = [device newBufferWithLength:K * M * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [device newBufferWithLength:N * M * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    float *inputs = x.contents, *outputs = y.contents;
    for (int i = 0; i < K * M; i++)
      inputs[i] = ((i * 37 % 31) - 15) / 32.f;
    id<MTLBuffer> packed =
        [device newBufferWithLength:K * M * sizeof(__fp16)
                            options:MTLResourceStorageModeShared];
    id<MTLComputePipelineState> pack =
        [device newComputePipelineStateWithFunction:
                    [lib newFunctionWithName:@"muse_pack"]
                                              error:&err];
    if (!pack) {
      NSLog(@"%@", err);
      return 1;
    }
    for (unsigned bits = 6; bits <= 8; bits += 2) {
      for (int path = 0; path < (bits == 6 ? 3 : 2); ++path) {
        bool expand = path == 2, wide = path == 1;
        NSString *name =
            expand ? @"muse_q6_expand"
                   : [NSString stringWithFormat:wide ? @"muse_long_q%u"
                                                     : @"muse_prompt_q%u",
                                                bits];
        id<MTLComputePipelineState> ps = [device
            newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                          error:&err];
        if (!ps) {
          NSLog(@"%@", err);
          return 1;
        }
        unsigned stride = bits == 6 ? 210 * K / 256 : 34 * K / 32;
        id<MTLBuffer> w =
            [device newBufferWithLength:N * stride
                                options:MTLResourceStorageModeShared];
        unsigned char *weights = w.contents;
        uint32_t state = 42;
        for (unsigned j = 0; j < N * stride; j++) {
          state = 1664525u * state + 1013904223u;
          weights[j] = state >> 24;
        }
        for (unsigned i = 0; i < N * stride; i += bits == 6 ? 210 : 34) {
          if (bits == 6) {
            for (unsigned j = 0; j < 16; j++)
              weights[i + 192 + j] = (int)(weights[i + 192 + j] % 15) - 7;
            scale(weights + i + 208, 1.f / 512);
          } else
            scale(weights + i, 1.f / 64);
        }
        NSArray *sizes = expand ? @[ @8 ]
                         : wide ? @[ @256, @257, @383, @384, @385, @511, @512 ]
                                : @[ @9, @32, @63, @64, @65, @129, @255 ];
        for (NSNumber *size in sizes) {
          unsigned m = size.unsignedIntValue;
          unsigned shape[] = {K, N, m, stride};
          memset(outputs, 0xff, y.length);
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          if (wide) {
            unsigned vectors = m * K / 4;
            [e setComputePipelineState:pack];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:packed offset:0 atIndex:1];
            [e setBytes:&vectors length:sizeof vectors atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((vectors + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
          [e setComputePipelineState:ps];
          [e setBuffer:w offset:0 atIndex:0];
          [e setBuffer:(wide ? packed : x) offset:0 atIndex:1];
          [e setBuffer:y offset:0 atIndex:2];
          [e setBytes:shape length:sizeof shape atIndex:3];
          unsigned tile = wide ? 128 : 64;
          [e dispatchThreadgroups:MTLSizeMake(N / (expand ? 16 : 64),
                                              (m + tile - 1) / tile, 1)
              threadsPerThreadgroup:MTLSizeMake(2 * tile, 1, 1)];
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (cb.error) {
            NSLog(@"%@", cb.error);
            return 1;
          }
          for (unsigned r = 0; r < m; r++)
            for (unsigned o = 0; o < N; o++) {
              float ref = 0;
              for (unsigned k = 0; k < K; k++)
                ref += inputs[r * K + k] *
                       coefficient(weights + stride * o, bits, k);
              if (outputs[r * N + o] != ref) {
                fprintf(stderr, "Q%u m=%u row=%u col=%u got %f expected %f\n",
                        bits, m, r, o, outputs[r * N + o], ref);
                return 1;
              }
            }
          if (m < M && !isnan(outputs[m * N]))
            return 1;
        }
        printf("PASS %s CPU/Metal, %lu shapes\n", name.UTF8String,
               (unsigned long)sizes.count);
      }
    }
  }
}
