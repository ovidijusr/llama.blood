// Measure 8-row verifier matrix products for the actual Glimmer dimensions.
// Run alone. Synthetic blocks use finite values for half scales.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [d newCommandQueue];
    NSString *s = [NSString stringWithContentsOfFile:@"src/kernels/common.metal"
                                            encoding:NSUTF8StringEncoding
                                               error:NULL];
    s = [s
        stringByAppendingString:
            [NSString stringWithContentsOfFile:@"src/kernels/matmul_dec.metal"
                                      encoding:NSUTF8StringEncoding
                                         error:NULL]];
    id<MTLBuffer> w = [d newBufferWithLength:160 * 1024 * 1024
                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> x = [d newBufferWithLength:8 * 19968 * 4
                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [d newBufferWithLength:8 * 19968 * 4
                                     options:MTLResourceStorageModeShared];
    arc4random_buf(w.contents, w.length);
    for (size_t i = 0; i < w.length; i += 2)
      ((uint16_t *)w.contents)[i / 2] &= 0xbfff;
    for (size_t i = 0; i < x.length / 4; i++)
      ((float *)x.contents)[i] = ((int)(i % 97) - 48) * 0.001f;
    for (NSNumber *n in @[ @8, @4, @2, @16 ]) {
      int groups = n.intValue;
      NSString *src = [s
          stringByReplacingOccurrencesOfString:@"SG8 = 8;"
                                    withString:
                                        [NSString stringWithFormat:@"SG8 = %d;",
                                                                   groups]];
      NSError *err = nil;
      id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
      if (!lib) {
        NSLog(@"%@", err);
        return 1;
      }
      for (NSString *type in @[ @"q6_K", @"q8_0" ]) {
        id<MTLFunction> fn = [lib
            newFunctionWithName:[NSString stringWithFormat:@"mul_mm_dec_%@_r8",
                                                           type]];
        id<MTLComputePipelineState> ps =
            [d newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) {
          NSLog(@"%@", err);
          return 1;
        }
        for (int shape = 0; shape < 3; shape++) {
          unsigned k = shape == 1 ? 19968 : 6656, out = shape == 0   ? 19968
                                                        : shape == 1 ? 6656
                                                                     : 4096;
          unsigned params[] = {k, out, 8,
                               k * ([type isEqual:@"q6_K"] ? 210 : 272) / 256};
          NSMutableArray *times = [NSMutableArray array];
          for (int i = 0; i < 8; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:w offset:0 atIndex:0];
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:params length:sizeof(params) atIndex:3];
            for (int j = 0; j < 12; j++)
              [e dispatchThreadgroups:MTLSizeMake(out / 16, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(groups * 32, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
              NSLog(@"%@", cb.error);
              return 1;
            }
            if (i)
              [times addObject:@((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 12)];
          }
          [times sortUsingSelector:@selector(compare:)];
          printf("%s %d %u %u %.2f\n", type.UTF8String, groups, k, out,
                 [times[3] doubleValue]);
        }
      }
    }
  }
}
