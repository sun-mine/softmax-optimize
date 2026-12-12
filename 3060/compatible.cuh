// Retain the FP32 reduction order used by the PyTorch 2.6 compatible path.
constexpr int kCompatibleThreads = 1024;

template <bool Max>
__device__ float compatible_reduce(float value, float* shared) {
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  __syncthreads();
  value = warp_reduce<Max>(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = warp_reduce<Max>(shared[lane]);
    if (lane == 0) shared[0] = value;
  }
  __syncthreads();
  return shared[0];
}

template <bool Max>
__device__ float compatible_step(float result, float value, float maximum) {
  if constexpr (Max) return max_with_nan(result, value);
  else return result + expf(value - maximum);
}

template <bool Max, typename T, bool IsFused>
__device__ float compatible_thread_reduce(Input<T, IsFused> in, int64_t row,
                                          float maximum, bool vector_layout) {
  float result = Max ? -CUDART_INF_F : 0.0f;
  int origin = 0;
  int size = in.cols;
  int tail = 0;
  if (!vector_layout) {
    const int shift = (row * in.cols) % 4;
    if (shift) {
      const int col = threadIdx.x - shift;
      if (col >= 0 && col < size) result = compatible_step<Max>(result, in.get(row, col), maximum);
      origin = blockDim.x - shift;
      size -= origin;
    }
    tail = size % (4 * blockDim.x);
  }
  for (int col = 4 * threadIdx.x; col < size - tail; col += 4 * blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      result = compatible_step<Max>(result, in.get(row, origin + col + i), maximum);
  }
  for (int col = size - tail + threadIdx.x; col < size; col += blockDim.x)
    result = compatible_step<Max>(result, in.get(row, origin + col), maximum);
  return result;
}

template <typename T, bool IsFused>
__global__ void compatible_block_kernel(Input<T, IsFused> in, T* out, bool vector_layout) {
  __shared__ float shared[kCompatibleThreads / kWarp];
  const int64_t row = blockIdx.x;
  const float maximum = compatible_reduce<true>(
      compatible_thread_reduce<true>(in, row, 0.0f, vector_layout), shared);
  const float sum = compatible_reduce<false>(
      compatible_thread_reduce<false>(in, row, maximum, vector_layout), shared);
  for (int col = threadIdx.x; col < in.cols; col += blockDim.x)
    out[row * in.cols + col] = T(expf(in.get(row, col) - maximum) / sum);
}

template <bool SaveExp, typename T, bool IsFused>
__global__ void compatible_smem_kernel(Input<T, IsFused> in, T* out) {
  extern __shared__ float cache[];
  float* shared = cache + in.cols;
  const int64_t row = blockIdx.x;
  float maximum = -CUDART_INF_F;
  for (int col = 4 * threadIdx.x; col < in.cols; col += 4 * blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float value = in.get(row, col + i);
      cache[col + i] = value;
      maximum = max_with_nan(maximum, value);
    }
  }
  maximum = compatible_reduce<true>(maximum, shared);
  float sum = 0.0f;
  for (int col = 4 * threadIdx.x; col < in.cols; col += 4 * blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float value = expf(cache[col + i] - maximum);
      sum += value;
      if constexpr (SaveExp) cache[col + i] = value;
    }
  }
  sum = compatible_reduce<false>(sum, shared);
  for (int col = threadIdx.x; col < in.cols; col += blockDim.x) {
    const float value = SaveExp ? cache[col] : expf(cache[col] - maximum);
    out[row * in.cols + col] = T(value / sum);
  }
}

template <typename T, bool IsFused>
void launch_compatible(Input<T, IsFused> in, T* out, int64_t rows, int variant, cudaStream_t stream) {
  constexpr int shared_limit = 48 * 1024;  // Default per-block limit on RTX 3060.
  constexpr int reduction_slots = kCompatibleThreads / kWarp;
  const auto shared_bytes = (in.cols + reduction_slots) * sizeof(float);
  const bool vector_layout = in.cols % 4 == 0 && shared_bytes < shared_limit;
  const bool cache_shape = in.cols == 2048 || in.cols == 4096;
  if (in.cols <= 1024) {
    launch_warp<true>(in, out, rows, 128, stream);
  } else if (cache_shape && variant == CacheInput) {
    compatible_smem_kernel<false><<<rows, kCompatibleThreads, shared_bytes, stream>>>(in, out);
  } else if (cache_shape && variant == CacheExp) {
    compatible_smem_kernel<true><<<rows, kCompatibleThreads, shared_bytes, stream>>>(in, out);
  } else {
    compatible_block_kernel<<<rows, kCompatibleThreads, 0, stream>>>(in, out, vector_layout);
  }
}
