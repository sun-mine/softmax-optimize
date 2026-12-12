#include "launchers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T value);

template <>
__device__ __forceinline__ float to_float<float>(float value) {
  return value;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half value) {
  return __half2float(value);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);

template <>
__device__ __forceinline__ float from_float<float>(float value) {
  return value;
}

template <>
__device__ __forceinline__ __half from_float<__half>(float value) {
  return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float max_with_nan(float a, float b) {
  if (isnan(a) || isnan(b)) {
    return CUDART_NAN_F;
  }
  return a > b ? a : b;
}

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = max_with_nan(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return value;
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ float block_reduce_max(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] = max_with_nan(shared[tid], shared[tid + stride]);
    }
    __syncthreads();
  }
  const float result = shared[0];
  // Callers immediately reuse the same shared buffer for the next reduction.
  // Ensure every thread has consumed the broadcast result first.
  __syncthreads();
  return result;
}

__device__ __forceinline__ float block_reduce_sum(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] += shared[tid + stride];
    }
    __syncthreads();
  }
  const float result = shared[0];
  __syncthreads();
  return result;
}

template <typename T>
__global__ void naive_softmax_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int64_t rows,
    int cols) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const T* row_input = input + row * cols;
  T* row_output = output + row * cols;

  float maximum = -CUDART_INF_F;
  for (int col = 0; col < cols; ++col) {
    maximum = max_with_nan(maximum, to_float(row_input[col]));
  }
  float sum = 0.0f;
  for (int col = 0; col < cols; ++col) {
    sum += expf(to_float(row_input[col]) - maximum);
  }
  for (int col = 0; col < cols; ++col) {
    row_output[col] = from_float<T>(expf(to_float(row_input[col]) - maximum) / sum);
  }
}

template <typename T>
__global__ void block_softmax_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int64_t rows,
    int cols) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  extern __shared__ float shared[];
  const T* row_input = input + row * cols;
  T* row_output = output + row * cols;

  float local_max = -CUDART_INF_F;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    local_max = max_with_nan(local_max, to_float(row_input[col]));
  }
  const float maximum = block_reduce_max(local_max, shared);

  float local_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    local_sum += expf(to_float(row_input[col]) - maximum);
  }
  const float sum = block_reduce_sum(local_sum, shared);

  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    row_output[col] = from_float<T>(expf(to_float(row_input[col]) - maximum) / sum);
  }
}

// One warp owns one row. For rows up to 1024 columns, all values stay in a
// fixed-size register array across max, sum, and store. Larger rows are routed
// to the block kernel by the launcher rather than spilling a huge array.
template <typename T, int ITEMS_PER_LANE>
__global__ void warp_softmax_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int64_t rows,
    int cols) {
  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  if (row >= rows) {
    return;
  }

  float values[ITEMS_PER_LANE];
  float local_max = -CUDART_INF_F;
#pragma unroll
  for (int item = 0; item < ITEMS_PER_LANE; ++item) {
    const int col = lane + item * 32;
    const float value = col < cols ? to_float(input[row * cols + col]) : -CUDART_INF_F;
    values[item] = value;
    local_max = max_with_nan(local_max, value);
  }
  const float maximum = __shfl_sync(0xffffffffu, warp_reduce_max(local_max), 0);

  float local_sum = 0.0f;
#pragma unroll
  for (int item = 0; item < ITEMS_PER_LANE; ++item) {
    local_sum += expf(values[item] - maximum);
  }
  const float sum = __shfl_sync(0xffffffffu, warp_reduce_sum(local_sum), 0);

#pragma unroll
  for (int item = 0; item < ITEMS_PER_LANE; ++item) {
    const int col = lane + item * 32;
    if (col < cols) {
      output[row * cols + col] = from_float<T>(expf(values[item] - maximum) / sum);
    }
  }
}

template <typename T>
struct VectorOps;

template <>
struct VectorOps<float> {
  static constexpr int width = 4;
  static constexpr int alignment = 16;
  using Vector = float4;

  __device__ static __forceinline__ void load(const float* pointer, float* values) {
    const Vector vector = *reinterpret_cast<const Vector*>(pointer);
    values[0] = vector.x;
    values[1] = vector.y;
    values[2] = vector.z;
    values[3] = vector.w;
  }

  __device__ static __forceinline__ void store(float* pointer, const float* values) {
    *reinterpret_cast<Vector*>(pointer) = make_float4(values[0], values[1], values[2], values[3]);
  }
};

template <>
struct VectorOps<__half> {
  static constexpr int width = 2;
  static constexpr int alignment = 4;
  using Vector = __half2;

  __device__ static __forceinline__ void load(const __half* pointer, float* values) {
    const float2 vector = __half22float2(*reinterpret_cast<const Vector*>(pointer));
    values[0] = vector.x;
    values[1] = vector.y;
  }

  __device__ static __forceinline__ void store(__half* pointer, const float* values) {
    *reinterpret_cast<Vector*>(pointer) = __floats2half2_rn(values[0], values[1]);
  }
};

template <>
struct VectorOps<__nv_bfloat16> {
  static constexpr int width = 2;
  static constexpr int alignment = 4;
  using Vector = __nv_bfloat162;

  __device__ static __forceinline__ void load(const __nv_bfloat16* pointer, float* values) {
    const float2 vector = __bfloat1622float2(*reinterpret_cast<const Vector*>(pointer));
    values[0] = vector.x;
    values[1] = vector.y;
  }

  __device__ static __forceinline__ void store(__nv_bfloat16* pointer, const float* values) {
    *reinterpret_cast<Vector*>(pointer) = __floats2bfloat162_rn(values[0], values[1]);
  }
};

template <typename T>
__global__ void vectorized_softmax_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int64_t rows,
    int cols) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  extern __shared__ float shared[];
  const T* row_input = input + row * cols;
  T* row_output = output + row * cols;
  constexpr int width = VectorOps<T>::width;
  constexpr int alignment = VectorOps<T>::alignment;

  const uintptr_t address = reinterpret_cast<uintptr_t>(row_input);
  int prefix = static_cast<int>(((alignment - address % alignment) % alignment) / sizeof(T));
  prefix = prefix < cols ? prefix : cols;
  const int vector_count = (cols - prefix) / width;
  const int tail = prefix + vector_count * width;

  float local_max = -CUDART_INF_F;
  for (int col = threadIdx.x; col < prefix; col += blockDim.x) {
    local_max = max_with_nan(local_max, to_float(row_input[col]));
  }
  for (int vector_index = threadIdx.x; vector_index < vector_count; vector_index += blockDim.x) {
    float values[width];
    VectorOps<T>::load(row_input + prefix + vector_index * width, values);
#pragma unroll
    for (int item = 0; item < width; ++item) {
      local_max = max_with_nan(local_max, values[item]);
    }
  }
  for (int col = tail + threadIdx.x; col < cols; col += blockDim.x) {
    local_max = max_with_nan(local_max, to_float(row_input[col]));
  }
  const float maximum = block_reduce_max(local_max, shared);

  float local_sum = 0.0f;
  for (int col = threadIdx.x; col < prefix; col += blockDim.x) {
    local_sum += expf(to_float(row_input[col]) - maximum);
  }
  for (int vector_index = threadIdx.x; vector_index < vector_count; vector_index += blockDim.x) {
    float values[width];
    VectorOps<T>::load(row_input + prefix + vector_index * width, values);
#pragma unroll
    for (int item = 0; item < width; ++item) {
      local_sum += expf(values[item] - maximum);
    }
  }
  for (int col = tail + threadIdx.x; col < cols; col += blockDim.x) {
    local_sum += expf(to_float(row_input[col]) - maximum);
  }
  const float sum = block_reduce_sum(local_sum, shared);

  for (int col = threadIdx.x; col < prefix; col += blockDim.x) {
    row_output[col] = from_float<T>(expf(to_float(row_input[col]) - maximum) / sum);
  }
  for (int vector_index = threadIdx.x; vector_index < vector_count; vector_index += blockDim.x) {
    float values[width];
    VectorOps<T>::load(row_input + prefix + vector_index * width, values);
#pragma unroll
    for (int item = 0; item < width; ++item) {
      values[item] = expf(values[item] - maximum) / sum;
    }
    VectorOps<T>::store(row_output + prefix + vector_index * width, values);
  }
  for (int col = tail + threadIdx.x; col < cols; col += blockDim.x) {
    row_output[col] = from_float<T>(expf(to_float(row_input[col]) - maximum) / sum);
  }
}

constexpr int kVectorizedHalfRowLength = 1025;

// One warp owns a row of 512 aligned half2 pairs and one scalar edge.
// Keep the input and then its exponents in registers across the reductions.
__global__ __launch_bounds__(256) void vectorized_half_warp_softmax_kernel(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    int64_t rows) {
  constexpr int pairs_per_lane = (kVectorizedHalfRowLength - 1) / (2 * 32);
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block +
      threadIdx.x / 32;
  if (row >= rows) {
    return;
  }

  const __half* row_input = input + row * kVectorizedHalfRowLength;
  __half* row_output = output + row * kVectorizedHalfRowLength;
  // The binding checks that input and output base alignments match.
  const int prefix = (reinterpret_cast<uintptr_t>(row_input) & 2) != 0;
  const int edge_col = prefix ? 0 : kVectorizedHalfRowLength - 1;
  const auto* pairs_in = reinterpret_cast<const __half2*>(row_input + prefix);
  auto* pairs_out = reinterpret_cast<__half2*>(row_output + prefix);

  __half2 pairs[pairs_per_lane];
  __half2 pair_max = __float2half2_rn(-CUDART_INF_F);
#pragma unroll
  for (int item = 0; item < pairs_per_lane; ++item) {
    pairs[item] = pairs_in[item * 32 + lane];
    pair_max = __hmax2_nan(pair_max, pairs[item]);
  }
  const float2 pair_maximum = __half22float2(pair_max);
  const float edge = lane == 0 ? to_float(row_input[edge_col]) : -CUDART_INF_F;
  const float lane_max = max_with_nan(max_with_nan(pair_maximum.x, pair_maximum.y), edge);
  const float maximum = __shfl_sync(0xffffffffu, warp_reduce_max(lane_max), 0);

  const float edge_exp = expf(edge - maximum);
  float2 exps[pairs_per_lane];
  float sum_low = edge_exp;
  float sum_high = 0.0f;
#pragma unroll
  for (int item = 0; item < pairs_per_lane; ++item) {
    const float2 values = __half22float2(pairs[item]);
    exps[item] = make_float2(expf(values.x - maximum), expf(values.y - maximum));
    sum_low += exps[item].x;
    sum_high += exps[item].y;
  }
  const float sum = warp_reduce_sum(sum_low + sum_high);
  const float inverse_sum = __shfl_sync(0xffffffffu, __frcp_rn(sum), 0);
#pragma unroll
  for (int item = 0; item < pairs_per_lane; ++item) {
    pairs_out[item * 32 + lane] = __floats2half2_rn(
        exps[item].x * inverse_sum, exps[item].y * inverse_sum);
  }
  if (lane == 0) {
    row_output[edge_col] = from_float<__half>(edge_exp * inverse_sum);
  }
}

struct OnlineState {
  float maximum;
  float sum;
};

__device__ __forceinline__ OnlineState online_add(OnlineState state, float value) {
  if (isnan(state.maximum) || isnan(state.sum) || isnan(value)) {
    return {CUDART_NAN_F, CUDART_NAN_F};
  }
  if (isinf(value) && value > 0.0f) {
    return {CUDART_INF_F, CUDART_NAN_F};
  }
  if (isinf(value) && value < 0.0f) {
    return state;
  }
  if (state.sum == 0.0f) {
    return {value, 1.0f};
  }
  const float new_max = value > state.maximum ? value : state.maximum;
  const float new_sum =
      state.sum * expf(state.maximum - new_max) + expf(value - new_max);
  return {new_max, new_sum};
}

__device__ __forceinline__ OnlineState online_combine(
    OnlineState a,
    OnlineState b) {
  if (isnan(a.maximum) || isnan(a.sum) || isnan(b.maximum) || isnan(b.sum)) {
    return {CUDART_NAN_F, CUDART_NAN_F};
  }
  if (a.sum == 0.0f) {
    return b;
  }
  if (b.sum == 0.0f) {
    return a;
  }
  const float maximum = a.maximum > b.maximum ? a.maximum : b.maximum;
  return {
      maximum,
      a.sum * expf(a.maximum - maximum) + b.sum * expf(b.maximum - maximum)};
}

template <typename T>
__global__ void online_softmax_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int64_t rows,
    int cols) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  extern __shared__ float storage[];
  float* shared_max = storage;
  float* shared_sum = storage + blockDim.x;
  const T* row_input = input + row * cols;

  OnlineState state{-CUDART_INF_F, 0.0f};
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    state = online_add(state, to_float(row_input[col]));
  }
  shared_max[threadIdx.x] = state.maximum;
  shared_sum[threadIdx.x] = state.sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      const OnlineState combined = online_combine(
          {shared_max[threadIdx.x], shared_sum[threadIdx.x]},
          {shared_max[threadIdx.x + stride], shared_sum[threadIdx.x + stride]});
      shared_max[threadIdx.x] = combined.maximum;
      shared_sum[threadIdx.x] = combined.sum;
    }
    __syncthreads();
  }
  const float maximum = shared_max[0];
  const float sum = shared_sum[0];
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    output[row * cols + col] =
        from_float<T>(expf(to_float(row_input[col]) - maximum) / sum);
  }
}

template <typename ScoreT, typename MaskT>
__device__ __forceinline__ float fused_value(
    const ScoreT* scores,
    const MaskT* mask,
    int64_t linear_index,
    int64_t mask_index,
    float scale) {
  // These explicit conversions reproduce eager low-precision semantics:
  // score * scale is rounded to ScoreT, then + mask is rounded to ScoreT,
  // before the FP32 softmax reduction begins.
  const ScoreT scaled = from_float<ScoreT>(to_float(scores[linear_index]) * scale);
  if (mask == nullptr) {
    return to_float(scaled);
  }
  const ScoreT masked =
      from_float<ScoreT>(to_float(scaled) + to_float(mask[mask_index]));
  return to_float(masked);
}

#include "compatible.cuh"

template <typename ScoreT, typename MaskT>
__global__ void fused_softmax_kernel(
    const ScoreT* __restrict__ scores,
    const MaskT* __restrict__ mask,
    ScoreT* __restrict__ output,
    int64_t rows,
    int cols,
    int heads,
    int queries,
    int64_t mask_stride_b,
    int64_t mask_stride_h,
    int64_t mask_stride_q,
    int64_t mask_stride_k,
    float scale) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  extern __shared__ float shared[];
  const int query = row % queries;
  const int64_t head_batch = row / queries;
  const int head = head_batch % heads;
  const int64_t batch = head_batch / heads;
  const int64_t mask_row =
      batch * mask_stride_b + head * mask_stride_h + query * mask_stride_q;

  float local_max = -CUDART_INF_F;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = row * cols + col;
    const float value = fused_value(
        scores, mask, index, mask_row + col * mask_stride_k, scale);
    local_max = max_with_nan(local_max, value);
  }
  const float maximum = block_reduce_max(local_max, shared);

  float local_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = row * cols + col;
    const float value = fused_value(
        scores, mask, index, mask_row + col * mask_stride_k, scale);
    local_sum += expf(value - maximum);
  }
  const float sum = block_reduce_sum(local_sum, shared);

  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = row * cols + col;
    const float value = fused_value(
        scores, mask, index, mask_row + col * mask_stride_k, scale);
    output[index] = from_float<ScoreT>(expf(value - maximum) / sum);
  }
}

template <typename T>
cudaError_t launch_warp(
    const T* input,
    T* output,
    int64_t rows,
    int cols,
    int block_size,
    cudaStream_t stream) {
  if (cols > 1024) {
    block_softmax_kernel<T><<<static_cast<unsigned int>(rows), block_size,
        block_size * sizeof(float), stream>>>(input, output, rows, cols);
    return cudaGetLastError();
  }
  const int threads = block_size > 256 ? 256 : block_size;
  const int warps = threads / 32;
  const unsigned int blocks = static_cast<unsigned int>((rows + warps - 1) / warps);
  if (cols <= 32) {
    warp_softmax_kernel<T, 1><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  } else if (cols <= 64) {
    warp_softmax_kernel<T, 2><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  } else if (cols <= 128) {
    warp_softmax_kernel<T, 4><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  } else if (cols <= 256) {
    warp_softmax_kernel<T, 8><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  } else if (cols <= 512) {
    warp_softmax_kernel<T, 16><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  } else {
    warp_softmax_kernel<T, 32><<<blocks, threads, 0, stream>>>(input, output, rows, cols);
  }
  return cudaGetLastError();
}

template <typename T>
cudaError_t launch_softmax_typed(
    const void* input,
    void* output,
    int64_t rows,
    int cols,
    int variant,
    int block_size,
    cudaStream_t stream) {
  const T* typed_input = static_cast<const T*>(input);
  T* typed_output = static_cast<T*>(output);
  switch (variant) {
    case FASTSOFTMAX_NAIVE: {
      constexpr int threads = 256;
      const unsigned int blocks =
          static_cast<unsigned int>((rows + threads - 1) / threads);
      naive_softmax_kernel<T><<<blocks, threads, 0, stream>>>(
          typed_input, typed_output, rows, cols);
      return cudaGetLastError();
    }
    case FASTSOFTMAX_BLOCK:
      block_softmax_kernel<T><<<static_cast<unsigned int>(rows), block_size,
          block_size * sizeof(float), stream>>>(typed_input, typed_output, rows, cols);
      return cudaGetLastError();
    case FASTSOFTMAX_WARP:
      return launch_warp(
          typed_input, typed_output, rows, cols, block_size, stream);
    case FASTSOFTMAX_VECTORIZED:
      if constexpr (std::is_same_v<T, __half>) {
        if (cols == kVectorizedHalfRowLength && block_size <= 256) {
          const int warps = block_size / 32;
          const auto blocks = static_cast<unsigned int>((rows + warps - 1) / warps);
          vectorized_half_warp_softmax_kernel<<<blocks, block_size, 0, stream>>>(
              typed_input, typed_output, rows);
          return cudaGetLastError();
        }
      }
      vectorized_softmax_kernel<T><<<static_cast<unsigned int>(rows), block_size,
          block_size * sizeof(float), stream>>>(typed_input, typed_output, rows, cols);
      return cudaGetLastError();
    case FASTSOFTMAX_ONLINE:
      online_softmax_kernel<T><<<static_cast<unsigned int>(rows), block_size,
          2 * block_size * sizeof(float), stream>>>(typed_input, typed_output, rows, cols);
      return cudaGetLastError();
    case FASTSOFTMAX_COMPATIBLE:
    case FASTSOFTMAX_COMPATIBLE_SMEM:
    case FASTSOFTMAX_COMPATIBLE_SMEM_EXP:
      return launch_compatible<T, false>({typed_input, nullptr, cols, 1, 1, 0, 0, 0, 0, 1.f}, typed_output, rows, stream, variant-FASTSOFTMAX_COMPATIBLE);
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename ScoreT, typename MaskT>
cudaError_t launch_fused_typed(
    const void* scores,
    const void* mask,
    void* output,
    int64_t rows,
    int cols,
    int heads,
    int queries,
    int64_t mask_stride_b,
    int64_t mask_stride_h,
    int64_t mask_stride_q,
    int64_t mask_stride_k,
    float scale,
    int block_size,
    int cache_mode,
    cudaStream_t stream) {
  if constexpr (std::is_same<ScoreT, MaskT>::value) {
    return launch_compatible<ScoreT, true>({static_cast<const ScoreT*>(scores), static_cast<const ScoreT*>(mask), cols, heads, queries, mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k, scale}, static_cast<ScoreT*>(output), rows, stream, cache_mode);
  }
  fused_softmax_kernel<ScoreT, MaskT><<<static_cast<unsigned int>(rows), block_size,
      block_size * sizeof(float), stream>>>(
      static_cast<const ScoreT*>(scores),
      static_cast<const MaskT*>(mask),
      static_cast<ScoreT*>(output),
      rows,
      cols,
      heads,
      queries,
      mask_stride_b,
      mask_stride_h,
      mask_stride_q,
      mask_stride_k,
      scale);
  return cudaGetLastError();
}

template <typename ScoreT>
cudaError_t dispatch_mask_type(
    const void* scores,
    const void* mask,
    void* output,
    int mask_type,
    int64_t rows,
    int cols,
    int heads,
    int queries,
    int64_t mask_stride_b,
    int64_t mask_stride_h,
    int64_t mask_stride_q,
    int64_t mask_stride_k,
    float scale,
    int block_size,
    int cache_mode,
    cudaStream_t stream) {
#define LAUNCH_MASK(MaskT) \
  return launch_fused_typed<ScoreT, MaskT>( \
      scores, mask, output, rows, cols, heads, queries, mask_stride_b, \
      mask_stride_h, mask_stride_q, mask_stride_k, scale, block_size, cache_mode, stream)
  switch (mask_type) {
    case FASTSOFTMAX_FLOAT32:
      LAUNCH_MASK(float);
    case FASTSOFTMAX_FLOAT16:
      LAUNCH_MASK(__half);
    case FASTSOFTMAX_BFLOAT16:
      LAUNCH_MASK(__nv_bfloat16);
    default:
      return cudaErrorInvalidValue;
  }
#undef LAUNCH_MASK
}

}  // namespace

cudaError_t launch_softmax_cuda(
    const void* input,
    void* output,
    int64_t rows,
    int cols,
    int scalar_type,
    int variant,
    int block_size,
    cudaStream_t stream) {
  switch (scalar_type) {
    case FASTSOFTMAX_FLOAT32:
      return launch_softmax_typed<float>(
          input, output, rows, cols, variant, block_size, stream);
    case FASTSOFTMAX_FLOAT16:
      return launch_softmax_typed<__half>(
          input, output, rows, cols, variant, block_size, stream);
    case FASTSOFTMAX_BFLOAT16:
      return launch_softmax_typed<__nv_bfloat16>(
          input, output, rows, cols, variant, block_size, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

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
    cudaStream_t stream) {
  (void)batches;
  switch (score_type) {
    case FASTSOFTMAX_FLOAT32:
      return dispatch_mask_type<float>(
          scores, mask, output, mask_type, rows, cols, heads, queries,
          mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
          scale, block_size, cache_mode, stream);
    case FASTSOFTMAX_FLOAT16:
      return dispatch_mask_type<__half>(
          scores, mask, output, mask_type, rows, cols, heads, queries,
          mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
          scale, block_size, cache_mode, stream);
    case FASTSOFTMAX_BFLOAT16:
      return dispatch_mask_type<__nv_bfloat16>(
          scores, mask, output, mask_type, rows, cols, heads, queries,
          mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
          scale, block_size, cache_mode, stream);
    default:
      return cudaErrorInvalidValue;
  }
}
