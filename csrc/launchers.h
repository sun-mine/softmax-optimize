#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

enum FastSoftmaxScalarType : int {
  FASTSOFTMAX_FLOAT32 = 0,
  FASTSOFTMAX_FLOAT16 = 1,
  FASTSOFTMAX_BFLOAT16 = 2,
};

enum FastSoftmaxVariant : int {
  FASTSOFTMAX_NAIVE = 0,
  FASTSOFTMAX_BLOCK = 1,
  FASTSOFTMAX_WARP = 2,
  FASTSOFTMAX_VECTORIZED = 3,
  FASTSOFTMAX_ONLINE = 4,
  FASTSOFTMAX_COMPATIBLE = 5,
  FASTSOFTMAX_COMPATIBLE_SMEM = 6,
  FASTSOFTMAX_COMPATIBLE_SMEM_EXP = 7,
};

cudaError_t launch_softmax_cuda(
    const void* input,
    void* output,
    int64_t rows,
    int cols,
    int scalar_type,
    int variant,
    int block_size,
    cudaStream_t stream);

cudaError_t launch_fused_softmax_cuda(
    const void* scores,
    const void* mask,
    void* output,
    int score_type,
    int mask_type,
    int64_t rows,
    int cols,
    int batches,
    int heads,
    int queries,
    int64_t mask_stride_b,
    int64_t mask_stride_h,
    int64_t mask_stride_q,
    int64_t mask_stride_k,
    float scale,
    int block_size,
    int cache_mode,
    cudaStream_t stream);
