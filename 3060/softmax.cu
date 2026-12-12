#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace {
constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kFastCols = 1025;

enum Variant { Naive, Block, Warp, Vectorized, Online, Compatible, CacheInput, CacheExp, Fused };

struct MaskLayout {
  int64_t strides[4];
  int heads, queries;
  float scale;
};

template <typename T, bool IsFused = false>
struct Input {
  const T* scores;
  int cols;
  const T* mask = nullptr;
  MaskLayout layout{};

  __device__ float get(int64_t row, int col) const {
    float value = static_cast<float>(scores[row * cols + col]);
    if constexpr (IsFused) {
      value = static_cast<float>(T(value * layout.scale));
      if (mask) {
        const int64_t head_batch = row / layout.queries;
        const auto& s = layout.strides;
        const int64_t index = head_batch / layout.heads * s[0] +
            head_batch % layout.heads * s[1] + row % layout.queries * s[2] + col * s[3];
        value = static_cast<float>(T(value + static_cast<float>(mask[index])));
      }
    }
    return value;
  }
};

__device__ __forceinline__ float max_with_nan(float a, float b) {
  return isnan(a) || isnan(b) ? CUDART_NAN_F : fmaxf(a, b);
}

template <bool Max>
__device__ __forceinline__ float combine(float a, float b) {
  if constexpr (Max) return max_with_nan(a, b);
  else return a + b;
}

template <bool Max, bool Xor = false>
__device__ __forceinline__ float warp_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset; offset /= 2) {
    const float other = Xor ? __shfl_xor_sync(kFullWarp, value, offset)
                            : __shfl_down_sync(kFullWarp, value, offset);
    value = combine<Max>(value, other);
  }
  return value;
}

template <bool Max>
__device__ float block_reduce(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride /= 2) {
    if (tid < stride) shared[tid] = combine<Max>(shared[tid], shared[tid + stride]);
    __syncthreads();
  }
  value = shared[0];
  __syncthreads();
  return value;
}

template <typename T>
__global__ void naive_softmax_kernel(Input<T> in, T* out, int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;

  float maximum = -CUDART_INF_F;
  float sum = 0.0f;
  for (int c = 0; c < in.cols; ++c) maximum = max_with_nan(maximum, in.get(row, c));
  for (int c = 0; c < in.cols; ++c) sum += expf(in.get(row, c) - maximum);
  for (int c = 0; c < in.cols; ++c) out[row * in.cols + c] = T(expf(in.get(row, c) - maximum) / sum);
}

template <typename T, bool IsFused>
__device__ void normalize_block(Input<T, IsFused> in, T* out, float* shared) {
  const int64_t row = blockIdx.x;
  float maximum = -CUDART_INF_F;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < in.cols; c += blockDim.x)
    maximum = max_with_nan(maximum, in.get(row, c));
  maximum = block_reduce<true>(maximum, shared);
  for (int c = threadIdx.x; c < in.cols; c += blockDim.x) sum += expf(in.get(row, c) - maximum);
  sum = block_reduce<false>(sum, shared);
  for (int c = threadIdx.x; c < in.cols; c += blockDim.x)
    out[row * in.cols + c] = T(expf(in.get(row, c) - maximum) / sum);
}

template <typename T>
__global__ void block_softmax_kernel(Input<T> in, T* out) {
  extern __shared__ float shared[];
  normalize_block(in, out, shared);
}

template <typename T>
__global__ void fused_softmax_kernel(Input<T, true> in, T* out) {
  extern __shared__ float shared[];
  normalize_block(in, out, shared);
}

template <int Items, bool Xor, typename T, bool IsFused>
__device__ void normalize_warp(Input<T, IsFused> in, T* out, int64_t rows) {
  const int lane = threadIdx.x % kWarp;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp) +
      threadIdx.x / kWarp;
  if (row >= rows) return;

  float values[Items];
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = i * kWarp + lane;
    values[i] = col < in.cols ? in.get(row, col) : -CUDART_INF_F;
    maximum = max_with_nan(maximum, values[i]);
  }
  maximum = warp_reduce<true, Xor>(maximum);
  if constexpr (!Xor) maximum = __shfl_sync(kFullWarp, maximum, 0);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    values[i] = expf(values[i] - maximum);
    sum += values[i];
  }
  sum = warp_reduce<false, Xor>(sum);
  if constexpr (!Xor) sum = __shfl_sync(kFullWarp, sum, 0);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = i * kWarp + lane;
    if (col < in.cols) out[row * in.cols + col] = T(values[i] / sum);
  }
}

template <int Items, typename T>
__global__ void warp_softmax_kernel(Input<T> in, T* out, int64_t rows) {
  normalize_warp<Items, false>(in, out, rows);
}

template <int Items, typename T, bool IsFused>
__global__ void compatible_warp_kernel(Input<T, IsFused> in, T* out, int64_t rows) {
  normalize_warp<Items, true>(in, out, rows);
}

template <int Items, bool CompatibleOrder, typename T, bool IsFused>
void launch_warp_size(Input<T, IsFused> in, T* out, int64_t rows, int threads,
                      cudaStream_t stream) {
  const int warps = threads / kWarp;
  const auto blocks = static_cast<unsigned>((rows + warps - 1) / warps);
  if constexpr (CompatibleOrder) {
    compatible_warp_kernel<Items><<<blocks, threads, 0, stream>>>(in, out, rows);
  } else {
    warp_softmax_kernel<Items><<<blocks, threads, 0, stream>>>(in, out, rows);
  }
}

template <bool CompatibleOrder, typename T, bool IsFused>
void launch_warp(Input<T, IsFused> in, T* out, int64_t rows, int threads, cudaStream_t stream) {
  if (in.cols <= 32) launch_warp_size<1, CompatibleOrder>(in, out, rows, threads, stream);
  else if (in.cols <= 64) launch_warp_size<2, CompatibleOrder>(in, out, rows, threads, stream);
  else if (in.cols <= 128) launch_warp_size<4, CompatibleOrder>(in, out, rows, threads, stream);
  else if (in.cols <= 256) launch_warp_size<8, CompatibleOrder>(in, out, rows, threads, stream);
  else if (in.cols <= 512) launch_warp_size<16, CompatibleOrder>(in, out, rows, threads, stream);
  else launch_warp_size<32, CompatibleOrder>(in, out, rows, threads, stream);
}

template <typename T>
constexpr int pack_width = sizeof(T) == 4 ? 4 : 2;

template <typename T>
struct alignas(pack_width<T> * sizeof(T)) Pack {
  T values[pack_width<T>];
};

template <typename T>
__global__ void vectorized_softmax_kernel(Input<T> in, T* out) {
  extern __shared__ float shared[];
  constexpr int width = pack_width<T>;
  constexpr int alignment = alignof(Pack<T>);
  const T* input = in.scores + static_cast<int64_t>(blockIdx.x) * in.cols;
  T* output = out + static_cast<int64_t>(blockIdx.x) * in.cols;
  const uintptr_t address = reinterpret_cast<uintptr_t>(input);
  const int prefix = min(in.cols, static_cast<int>((alignment - address % alignment) %
      alignment / sizeof(T)));
  const int vectors = (in.cols - prefix) / width;
  const int tail = prefix + vectors * width;
  const int tid = threadIdx.x;
  const int edge = tid < prefix ? tid : tail + tid - prefix;
  const bool has_edge = edge < in.cols;
  const float edge_value = has_edge ? static_cast<float>(input[edge]) : -CUDART_INF_F;
  const auto* input_packs = reinterpret_cast<const Pack<T>*>(input + prefix);
  auto* output_packs = reinterpret_cast<Pack<T>*>(output + prefix);

  float maximum = edge_value;
  for (int p = tid; p < vectors; p += blockDim.x) {
    const auto pack = input_packs[p];
#pragma unroll
    for (int i = 0; i < width; ++i)
      maximum = max_with_nan(maximum, static_cast<float>(pack.values[i]));
  }
  maximum = block_reduce<true>(maximum, shared);
  const float edge_exp = has_edge ? expf(edge_value - maximum) : 0.0f;
  float sum = tid < prefix ? edge_exp : 0.0f;
  for (int p = tid; p < vectors; p += blockDim.x) {
    const auto pack = input_packs[p];
#pragma unroll
    for (int i = 0; i < width; ++i) sum += expf(static_cast<float>(pack.values[i]) - maximum);
  }
  if (has_edge && tid >= prefix) sum += edge_exp;
  sum = block_reduce<false>(sum, shared);
  for (int p = tid; p < vectors; p += blockDim.x) {
    auto pack = input_packs[p];
#pragma unroll
    for (int i = 0; i < width; ++i)
      pack.values[i] = T(expf(static_cast<float>(pack.values[i]) - maximum) / sum);
    output_packs[p] = pack;
  }
  if (has_edge) output[edge] = T(edge_exp / sum);
}

// The RTX 3060 fast path keeps each row's input and exponentials in registers.
__global__ __launch_bounds__(256) void vectorized_half_warp_softmax_kernel(
    const __half* __restrict__ input, __half* __restrict__ output, int64_t rows) {
  const int lane = threadIdx.x % kWarp;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarp) +
      threadIdx.x / kWarp;
  if (row >= rows) return;

  input += row * kFastCols;
  output += row * kFastCols;
  const int prefix = row % 2;
  const int edge_col = prefix ? 0 : kFastCols - 1;
  const auto* input_pairs = reinterpret_cast<const __half2*>(input + prefix);
  auto* output_pairs = reinterpret_cast<__half2*>(output + prefix);
  constexpr int pairs_per_lane = (kFastCols - 1) / (2 * kWarp);

  __half2 pairs[pairs_per_lane];
  auto pair_max = __float2half2_rn(-CUDART_INF_F);
#pragma unroll
  for (int i = 0; i < pairs_per_lane; ++i) {
    pairs[i] = input_pairs[i * kWarp + lane];
    pair_max = __hmax2_nan(pair_max, pairs[i]);
  }
  const float edge = lane == 0 ? __half2float(input[edge_col]) : -CUDART_INF_F;
  const float2 maxima = __half22float2(pair_max);
  const float lane_max = max_with_nan(max_with_nan(maxima.x, maxima.y), edge);
  const float maximum = __shfl_sync(kFullWarp, warp_reduce<true>(lane_max), 0);

  const float edge_exp = expf(edge - maximum);
  float2 exps[pairs_per_lane];
  float sum_low = edge_exp;
  float sum_high = 0.0f;
#pragma unroll
  for (int i = 0; i < pairs_per_lane; ++i) {
    const float2 values = __half22float2(pairs[i]);
    exps[i] = make_float2(expf(values.x - maximum), expf(values.y - maximum));
    sum_low += exps[i].x;
    sum_high += exps[i].y;
  }
  const float sum = warp_reduce<false>(sum_low + sum_high);
  const float inverse_sum = __shfl_sync(kFullWarp, __frcp_rn(sum), 0);
#pragma unroll
  for (int i = 0; i < pairs_per_lane; ++i) {
    output_pairs[i * kWarp + lane] =
        __floats2half2_rn(exps[i].x * inverse_sum, exps[i].y * inverse_sum);
  }
  if (lane == 0) output[edge_col] = __float2half_rn(edge_exp * inverse_sum);
}

struct OnlineState {
  float maximum, sum;
};

__device__ OnlineState online_combine(OnlineState a, OnlineState b) {
  const float maximum = max_with_nan(a.maximum, b.maximum);
  if (isnan(maximum) || maximum == CUDART_INF_F) return {maximum, CUDART_NAN_F};
  if (a.sum == 0.0f) return b;
  if (b.sum == 0.0f) return a;
  return {maximum, a.sum * expf(a.maximum - maximum) + b.sum * expf(b.maximum - maximum)};
}

template <typename T>
__global__ void online_softmax_kernel(Input<T> in, T* out) {
  extern __shared__ OnlineState states[];
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  OnlineState state{-CUDART_INF_F, 0.0f};
  for (int c = tid; c < in.cols; c += blockDim.x) {
    const float value = in.get(row, c);
    state = online_combine(state, {value, value == -CUDART_INF_F ? 0.0f : 1.0f});
  }
  states[tid] = state;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride /= 2) {
    if (tid < stride) states[tid] = online_combine(states[tid], states[tid + stride]);
    __syncthreads();
  }
  state = states[0];
  for (int c = tid; c < in.cols; c += blockDim.x)
    out[row * in.cols + c] = T(expf(in.get(row, c) - state.maximum) / state.sum);
}

#include "compatible.cuh"
#include "fp32.cuh"
#include "bf16.cuh"

template <typename T>
void launch_vectorized(Input<T> in, T* out, int64_t rows, int threads, cudaStream_t stream) {
  constexpr int alignment = alignof(Pack<T>);
  const bool aligned = reinterpret_cast<uintptr_t>(in.scores) % alignment ==
      reinterpret_cast<uintptr_t>(out) % alignment;
  const auto blocks = static_cast<unsigned>(rows);
  const size_t shared = threads * sizeof(float);
  if (!aligned) {
    block_softmax_kernel<<<blocks, threads, shared, stream>>>(in, out);
    return;
  }
  if constexpr (std::is_same_v<T, __half>) {
    if (in.cols == kFastCols && threads <= 256 &&
        reinterpret_cast<uintptr_t>(in.scores) % alignment == 0) {
      const int warps = threads / kWarp;
      vectorized_half_warp_softmax_kernel<<<(rows + warps - 1) / warps, threads, 0, stream>>>(
          in.scores, out, rows);
      return;
    }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (reinterpret_cast<uintptr_t>(in.scores) % alignof(bf16::Pack) == 0 &&
        reinterpret_cast<uintptr_t>(out) % alignof(bf16::Pack) == 0) {
      if (in.cols == 512 && threads <= 256) {
        bf16::launch<512, 16>(in.scores, out, rows, threads, stream);
        return;
      }
      if (in.cols == 4096 && threads == 128) {
        bf16::launch<4096, 128>(in.scores, out, rows, threads, stream);
        return;
      }
      if (in.cols == 4096 && threads == 256) {
        bf16::launch<4096, 256>(in.scores, out, rows, threads, stream);
        return;
      }
      if (in.cols == 4096 && threads == 512) {
        bf16::launch<4096, 512>(in.scores, out, rows, threads, stream);
        return;
      }
    }
  } else if constexpr (std::is_same_v<T, float>) {
    if (reinterpret_cast<uintptr_t>(in.scores) % alignment == 0) {
      const auto* input = reinterpret_cast<const float4*>(in.scores);
      auto* output = reinterpret_cast<float4*>(out);
      if (in.cols == 512) {
        constexpr int row_threads = 16;
        const int rows_per_block = threads / row_threads;
        fp32::vectorized_cached_kernel<512, row_threads>
            <<<(rows + rows_per_block - 1) / rows_per_block, threads, 0, stream>>>(input, output, rows);
        return;
      }
      if (in.cols == 4096 && threads == 256) {
        fp32::vectorized_cached_kernel<4096, 256><<<blocks, threads, 0, stream>>>(input, output, rows);
        return;
      }
      if (in.cols == 4096 && threads == 512) {
        fp32::vectorized_cached_kernel<4096, 512><<<blocks, threads, 0, stream>>>(input, output, rows);
        return;
      }
    }
  }
  vectorized_softmax_kernel<<<blocks, threads, shared, stream>>>(in, out);
}

template <typename T>
int launch(const void* scores, const void* mask, void* output, int64_t rows, int cols,
           int variant, int threads, const MaskLayout* layout, cudaStream_t stream) {
  const auto* input = static_cast<const T*>(scores);
  auto* out = static_cast<T*>(output);
  const auto blocks = static_cast<unsigned>(rows);
  const size_t shared = threads * sizeof(float);
  if (layout) {
    const Input<T, true> in{input, cols, static_cast<const T*>(mask), *layout};
    if (variant == Fused) fused_softmax_kernel<<<blocks, threads, shared, stream>>>(in, out);
    else launch_compatible(in, out, rows, variant, stream);
  } else {
    const Input<T> in{input, cols};
    switch (variant) {
      case Naive:
        naive_softmax_kernel<<<(rows + threads - 1) / threads, threads, 0, stream>>>(in, out, rows);
        break;
      case Warp:
        if (cols <= 1024) {
          launch_warp<false>(in, out, rows, threads > 256 ? 256 : threads, stream);
          break;
        }
        [[fallthrough]];
      case Block:
        block_softmax_kernel<<<blocks, threads, shared, stream>>>(in, out);
        break;
      case Vectorized:
        launch_vectorized(in, out, rows, threads, stream);
        break;
      case Online:
        online_softmax_kernel<<<blocks, threads, threads * sizeof(OnlineState), stream>>>(in, out);
        break;
      default:
        launch_compatible(in, out, rows, variant, stream);
    }
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" __declspec(dllexport) int softmax_cuda(
    const void* scores, const void* mask, void* out, int64_t rows, int cols, int dtype,
    int variant, int threads, const MaskLayout* layout, cudaStream_t stream) {
  switch (dtype) {
    case 0: return launch<float>(scores, mask, out, rows, cols, variant, threads, layout, stream);
    case 1: return launch<__half>(scores, mask, out, rows, cols, variant, threads, layout, stream);
    case 2: return launch<__nv_bfloat16>(scores, mask, out, rows, cols, variant, threads, layout, stream);
    default: return cudaErrorInvalidValue;
  }
}
