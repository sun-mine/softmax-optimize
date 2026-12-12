// Register-resident FP32 softmax for aligned rows on sm_86.
namespace fp32 {
constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ float nan_max(float a, float b) {
  float result;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

template <bool Max>
__device__ __forceinline__ float combine(float a, float b) {
  if constexpr (Max) return nan_max(a, b);
  else return a + b;
}

template <bool Max, int Threads>
__device__ __forceinline__ float reduce(float value, float* shared) {
  constexpr int width = Threads < kWarp ? Threads : kWarp;
  unsigned mask = kFullWarp;
  if constexpr (Threads < kWarp) {
    const int group = threadIdx.x % kWarp / Threads;
    mask = (kFullWarp >> (kWarp - Threads)) << (group * Threads);
  }
#pragma unroll
  for (int step = width / 2; step > 0; step /= 2)
    value = combine<Max>(value, __shfl_down_sync(mask, value, step, width));
  if constexpr (Threads > kWarp) {
    const int lane = threadIdx.x % kWarp;
    if (lane == 0) shared[threadIdx.x / kWarp] = value;
    __syncthreads();
    constexpr int warps = Threads / kWarp;
    value = lane < warps ? shared[lane] : (Max ? -CUDART_INF_F : 0.0f);
#pragma unroll
    for (int step = warps / 2; step > 0; step /= 2)
      value = combine<Max>(value, __shfl_down_sync(kFullWarp, value, step));
  }
  return __shfl_sync(mask, value, 0, width);
}

template <int Cols, int Threads>
__global__ void vectorized_cached_kernel(
    const float4* __restrict__ input, float4* __restrict__ output, int64_t rows) {
  constexpr int packs_per_row = Cols / 4;
  constexpr int packs_per_thread = packs_per_row / Threads;
  constexpr int warps = Threads > kWarp ? Threads / kWarp : 1;
  // Separate scratch slots let both reductions use a single barrier each.
  __shared__ float max_scratch[warps];
  __shared__ float sum_scratch[warps];
  const int rows_per_block = blockDim.x / Threads;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block +
      threadIdx.x / Threads;
  if (row >= rows) return;

  const int lane = threadIdx.x % Threads;
  input += row * packs_per_row + lane;
  output += row * packs_per_row + lane;
  float4 packs[packs_per_thread];
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    const float4 v = input[i * Threads];
    packs[i] = v;
    maximum = nan_max(maximum, nan_max(nan_max(v.x, v.y), nan_max(v.z, v.w)));
  }
  maximum = reduce<true, Threads>(maximum, max_scratch);

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    const auto v = packs[i];
    const auto e = make_float4(expf(v.x - maximum), expf(v.y - maximum),
                               expf(v.z - maximum), expf(v.w - maximum));
    packs[i] = e;
    sum += (e.x + e.y) + (e.z + e.w);
  }
  const float inverse_sum = __frcp_rn(reduce<false, Threads>(sum, sum_scratch));
#pragma unroll
  for (int i = 0; i < packs_per_thread; ++i) {
    const auto e = packs[i];
    const auto result = make_float4(e.x * inverse_sum, e.y * inverse_sum,
                                    e.z * inverse_sum, e.w * inverse_sum);
    if constexpr (Threads == 512) {
      __stcs(output + i * Threads, result);
    } else {
      output[i * Threads] = result;
    }
  }
}
}  // namespace fp32
